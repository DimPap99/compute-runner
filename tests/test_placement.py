"""Placement of jobs not pinned to an account (D-6), and estimates shown to people and agents (D-7)."""

import dataclasses
import json
import time

import pytest
from typer.testing import CliRunner

from compute_runner import Client, JobSpec
from compute_runner.cli import app
from compute_runner.estimates import Estimate
from compute_runner.worker import Discovery, DiscoveryFile, dispatch
from compute_runner.worker.placement import Slots, min_min

from conftest import FakeProvider, checkpoints, due, make_config, record_run

HOME, OTHER = "kaggle:tester", "kaggle:other"
# A job's expected run on the slower and the faster account, in seconds; far apart, so the choice is clear.
SLOW, FAST = 1000.0, 50.0
# Seconds until the run holding the faster account's only slot should end.
BUSY_LEFT = 100.0
# A run on the slower account that ends before the faster slot frees and runs it (BUSY_LEFT + FAST).
SOONER = 120.0
# Earlier runs behind each fake estimate; any count of at least two.
RUNS = 3
# Run times of the short and the long job in the aging test; the long one takes ten times as long.
SHORT, LONG = 10.0, 100.0
# Cycles the long job has waited: ζ = 1 + 100/10 = 11 brings LONG/ζ ≈ 9.1 below SHORT.
WAITED = 100
# A job's estimated peak memory, in bytes.
PEAK = 8 * 2**30
# Two earlier runs of a workload, in seconds: mean 110 s, so an estimate is easy to check.
HISTORY = (100.0, 120.0)
# A fake estimate's interval, as a factor of its expected run: from a half to twice the run.
SPREAD = 2.0


class FakeEstimator:
    """Estimates from a table of expected run seconds by (workload name, account), with SPREAD's
    interval, and remaining seconds of launched jobs by workload name; fields overrides Estimate's
    other figures."""

    def __init__(self, runs, remaining=None, **fields):
        self.runs, self.left, self.fields = runs, remaining or {}, fields

    def estimate(self, job, account):
        seconds = self.runs.get((job.spec.name, account))
        if seconds is None:
            return None
        low, high = seconds / SPREAD, seconds * SPREAD
        found = Estimate(account, seconds, low, high, RUNS, "name+account", 0.0, 0.0, None, None)
        return dataclasses.replace(found, **self.fields)

    def remaining(self, job, now):
        return self.left.get(job.spec.name)


def estimated(monkeypatch, runs, remaining=None, **fields) -> FakeEstimator:
    """Make the worker's dispatch cycles use a FakeEstimator; the test may change its table later."""
    fake = FakeEstimator(runs, remaining, **fields)
    monkeypatch.setattr(dispatch, "Estimator", lambda history, config: fake)
    return fake


def named(spec, name, **changes):
    return spec.model_copy(update={"name": name, **changes})


# Min-min, without a worker ----------------------------------------------------------------------


def test_d6_min_min_gives_short_jobs_their_fastest_slot_first():
    # Both jobs are fastest on a; the short one, listed last, gets it, and the long one is
    # better off on b (finishing at 45) than behind it on a (finishing at 50).
    etc = {"long": {"a": 40.0, "b": 45.0}, "short": {"a": 10.0, "b": 50.0}}
    mapped = min_min(etc, Slots({"a": [0.0], "b": [0.0]}), {"long": 0, "short": 0}, 0.0)
    assert mapped == {"short": ("a", 0.0, 10.0), "long": ("b", 0.0, 45.0)}


def test_d6_aging_lets_a_long_waiting_job_go_before_a_shorter_one():
    etc = {"long": {"a": LONG}, "short": {"a": SHORT}}
    fresh = min_min(etc, Slots({"a": [0.0]}), {"long": 0, "short": 0}, 0.0)
    aged = min_min(etc, Slots({"a": [0.0]}), {"long": WAITED, "short": 0}, 0.0)
    assert fresh["short"].start == 0.0 and fresh["long"].start == SHORT
    assert aged["long"].start == 0.0 and aged["short"].start == LONG


def test_d6_aging_weighs_the_time_until_completion_not_the_clock():
    # On the real clock, one mapping event of age (ζ = 1.1) must not outweigh a hundredfold shorter run.
    now, etc = 1.8e9, {"long": {"a": LONG * 100}, "short": {"a": LONG}}
    mapped = min_min(etc, Slots({"a": [now]}), {"long": 1, "short": 0}, now)
    assert mapped["short"].start == now and mapped["long"].start == now + LONG


# Placement in the worker -------------------------------------------------------------------------


def test_d6_a_job_waits_for_a_busy_slot_only_when_it_would_finish_sooner_there(two_accounts, monkeypatch):
    client, home, other, spec = two_accounts
    client.config.placement = "estimate"
    for account in client.config.accounts:
        account.cpu_limit = 1
    fake = estimated(monkeypatch, {("train", HOME): SLOW, ("train", OTHER): FAST}, {"busy": BUSY_LEFT})
    client.submit(named(spec, "busy"), account=OTHER)
    worker = client.worker()
    worker.tick()
    job = client.submit(named(spec, "train"))
    worker.tick()
    waiting = client.get(job.id)
    assert waiting.state == "queued" and waiting.account == HOME and not home.pushes
    assert waiting.wait_reason.startswith(f"Waiting for a CPU slot on {OTHER}, where it should finish")
    assert "expected free at" in waiting.wait_reason and waiting.suggested_account is None
    # Once the home account would finish it before the busy slot frees and runs it, it starts there.
    fake.runs[("train", HOME)] = SOONER
    worker.tick()
    started = client.get(job.id)
    assert started.state == "remote_queued" and started.account == HOME and len(home.pushes) == 1


@pytest.mark.parametrize(("waited", "first"), [(0, "short"), (WAITED, "long")])
def test_d6_aging_starts_a_job_remapped_many_times(setup, monkeypatch, waited, first):
    client, backend, spec = setup
    client.config.placement = "estimate"
    client.config.accounts[0].cpu_limit = 1
    estimated(monkeypatch, {("long", HOME): LONG, ("short", HOME): SHORT})
    jobs = {name: client.submit(named(spec, name)) for name in ("long", "short")}
    client.store.update(jobs["long"].id, created_at=time.time() - waited * client.config.poll_seconds)
    client.worker().tick()
    states = {name: client.get(job.id).state for name, job in jobs.items()}
    assert states[first] == "remote_queued" and list(states.values()).count("queued") == 1


def test_d6_pinned_jobs_are_never_placed(two_accounts, monkeypatch):
    client, home, other, spec = two_accounts
    client.config.placement = "estimate"
    estimated(monkeypatch, {("train", HOME): SLOW, ("train", OTHER): FAST})
    pinned = client.submit(named(spec, "train"), account=HOME)
    free = client.submit(named(spec, "train"))
    client.worker().tick()
    pinned, free = client.get(pinned.id), client.get(free.id)
    assert pinned.pinned and pinned.account == HOME and pinned.state == "remote_queued"
    assert not free.pinned and free.account == OTHER and free.state == "remote_queued"
    assert [attempt.account for attempt in free.attempts] == [OTHER]


@pytest.mark.parametrize("setting", ["preference", "estimate"])
def test_d6_jobs_without_estimates_take_the_earliest_free_slot(tmp_path, monkeypatch, setting):
    # Home is full; of the two free accounts, preference order lists zeta before alpha.
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    config = make_config(tmp_path, "tester", "zeta", "alpha", placement=setting, failover="auto")
    config.accounts[0].cpu_limit = 1
    providers = {account.id: FakeProvider(config.state_dir, account.user) for account in config.accounts}
    providers[HOME].external = {"tester/own-notebook": "cpu"}
    client = Client(config=config, providers=providers)
    estimated(monkeypatch, {})
    script = tmp_path / "train.py"
    script.write_text("print('training')\n")
    job = client.submit(JobSpec(source=script, name="train"))
    client.worker().tick()
    job = client.get(job.id)
    assert job.account == "kaggle:zeta" and job.state == "remote_queued"
    assert [len(providers[account].pushes) for account in providers] == [0, 1, 0]


@pytest.mark.parametrize("short_of", ["memory", "gpu time"])
def test_d6_placement_keeps_a_job_off_an_account_short_of_memory_or_gpu_time(
    two_accounts, monkeypatch, short_of
):
    client, home, other, spec = two_accounts
    client.config.placement = "estimate"
    estimated(monkeypatch, {("train", HOME): SLOW, ("train", OTHER): FAST}, memory_peak=PEAK)
    if short_of == "memory":
        # A run measured other's machine; the estimator is fake, so the run estimates nothing.
        record_run(client.history, OTHER, FAST, name="probe", machine={"memory_bytes": PEAK // 2})
    else:
        # Between the run's expected time, FAST, and its upper estimate, SPREAD × FAST.
        other.gpu_seconds = FAST * (1 + SPREAD) / 2
    job = client.submit(named(spec, "train", gpu=True))
    client.worker().tick()
    job = client.get(job.id)
    assert job.account == HOME and job.state == "remote_queued" and not other.pushes


def test_d6_estimate_placement_moves_a_job_to_the_account_its_history_says_is_faster(two_accounts):
    client, home, other, spec = two_accounts
    client.config.placement = "estimate"
    for seconds in HISTORY:
        record_run(client.history, HOME, seconds * 10)
        record_run(client.history, OTHER, seconds)
    job = client.submit(named(spec, "train"))
    client.worker().tick()
    job = client.get(job.id)
    assert job.account == OTHER and job.state == "remote_queued" and not job.pinned
    assert len(other.pushes) == 1 and not home.pushes


def test_d6_naming_an_account_pins_a_job_and_its_reruns(two_accounts):
    client, home, other, spec = two_accounts
    checkpoints(home)
    free = client.submit(spec)
    pinned = client.submit(spec, account=HOME, request_key="named")
    assert not free.pinned and pinned.pinned
    assert client.submit(spec, account=HOME, request_key="named").id == pinned.id
    client.worker().tick()
    for job in (free, pinned):
        home.remote[client.get(job.id).remote_ref] = dict(state="COMPLETE", error=None)
        due(client, job.id)
    client.worker().tick()
    assert client.retry(pinned.id).pinned and not client.retry(free.id).pinned
    assert client.retry(free.id, account=HOME).pinned
    assert client.continue_run(pinned.id).pinned and not client.continue_run(free.id).pinned
    assert client.continue_run(free.id, account=OTHER).pinned
    assert client.move(client.submit(spec).id, OTHER).pinned


# Estimates shown -------------------------------------------------------------------------------


@pytest.fixture
def three_accounts(tmp_path, monkeypatch):
    """kaggle:tester and kaggle:other with two earlier runs of train on tester, and kaggle:refuses,
    whose check refuses every workload; the worker's last discovery found every account free."""

    class Refusing(FakeProvider):
        def check(self, spec):
            raise ValueError("This account runs nothing")

    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    config = make_config(tmp_path, "tester", "other", "refuses")
    providers = {
        HOME: FakeProvider(config.state_dir),
        OTHER: FakeProvider(config.state_dir, "other"),
        "kaggle:refuses": Refusing(config.state_dir, "refuses"),
    }
    client = Client(config=config, providers=providers)
    for seconds in HISTORY:
        record_run(client.history, HOME, seconds)
    free = {account: Discovery(checked_at=time.time()) for account in providers}
    DiscoveryFile(config.state_dir).save(free)
    script = tmp_path / "train.py"
    script.write_text("print('training')\n")
    return client, JobSpec(source=script, name="train")


def test_d7_estimate_lists_every_eligible_account_with_its_category(three_accounts):
    client, spec = three_accounts
    found = client.agent().estimate([spec])
    assert found["total"] == 1 and found["jobs"][0]["name"] == "train"
    accounts = found["jobs"][0]["accounts"]
    assert [entry["account"] for entry in accounts] == [HOME, OTHER]
    # Its own runs on tester; elsewhere, the same workload's runs on any account.
    assert [(entry["category"], entry["runs"]) for entry in accounts] == [
        ("name+params+account", 2),
        ("name+params", 2),
    ]
    home = accounts[0]
    assert home["run"]["low"] < home["run"]["seconds"] == sum(HISTORY) / 2 < home["run"]["high"]
    assert home["start"] is not None and home["finish"] >= home["start"]
    assert {"setup", "upload", "memory_peak"} <= set(home)
    unseen = client.agent().estimate([spec.model_copy(update={"name": "new"})])["jobs"][0]["accounts"]
    assert all(entry["run"] is None and entry["note"].startswith("No estimate") for entry in unseen)


def test_d7_a_dry_run_and_a_queued_job_get_the_same_estimates(three_accounts, monkeypatch):
    client, spec = three_accounts
    monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)
    runner = CliRunner()

    def command(*args):
        result = runner.invoke(app, list(args))
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    def figures(entries):
        """Each account's estimate without start and finish, which name the minute of the request."""
        timed = {"start", "finish"}
        return [{key: value for key, value in entry.items() if key not in timed} for entry in entries]

    expected = figures(client.agent().estimate([spec])["jobs"][0]["accounts"])
    assert [entry["run"]["seconds"] for entry in expected] == [sum(HISTORY) / 2] * 2
    workload = [str(spec.source), "--name", "train"]
    preview = command("agent", "submit", *workload, "--request-key", "k", "--dry-run")
    assert figures(preview["estimates"][0]["accounts"]) == expected and client.list() == []
    assert figures(command("--json", "submit", *workload, "--dry-run")[0]["estimates"]) == expected
    assert figures(command("agent", "estimate", *workload)["jobs"][0]["accounts"]) == expected
    job = client.submit(spec)
    by_id = command("agent", "estimate", job.id[:8])
    assert by_id["job_id"] == job.id and figures(by_id["jobs"][0]["accounts"]) == expected


def test_d7_a_dry_run_scans_each_workload_once(three_accounts, monkeypatch):
    client, spec = three_accounts
    scanned, preview = [], client.preview

    def counted(found, account=None):
        scanned.append(found.name)
        return preview(found, account)

    monkeypatch.setattr(client, "preview", counted)
    found = client.agent().preview([spec, named(spec, "eval")])
    assert scanned == ["train", "eval"]
    assert [job["name"] for job in found["estimates"]] == ["train", "eval"]


def test_d7_summaries_show_the_expected_run_and_a_launched_jobs_finish(setup):
    client, backend, spec = setup
    for seconds in HISTORY:
        record_run(client.history, HOME, seconds)
    job = client.submit(named(spec, "train"))
    unseen = client.submit(named(spec, "new"))
    summaries = {item["id"]: item for item in client.agent().status()["jobs"]}
    assert summaries[job.id]["estimate"] == {"run": round(sum(HISTORY) / 2), "runs": len(HISTORY)}
    assert "estimate" not in summaries[unseen.id]
    client.worker().tick()
    launched = client.agent().status([job.id])["jobs"][0]
    assert launched["state"] == "remote_queued" and launched["estimate"]["finish"]


def test_init_saves_the_placement_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("KGR_STATE_DIR", str(tmp_path / "state"))
    runner = CliRunner()
    result = runner.invoke(app, ["--json", "init", "--placement", "estimate"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["placement"] == "estimate"
    assert json.loads((tmp_path / "config/config.json").read_text())["placement"] == "estimate"
    result = runner.invoke(app, ["init", "--placement", "sometimes"])
    assert isinstance(result.exception, ValueError) and "placement" in str(result.exception)

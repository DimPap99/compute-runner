import json
import os
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from test_admission import Machine
from typer.testing import CliRunner

from compute_runner import Account, AgentClient, Client, Config, JobSpec
from compute_runner.cli import app
from compute_runner.models import Attempt, JobRecord, SshSettings
from compute_runner.providers import RemoteError
from compute_runner.store import Store
from compute_runner.worker import Discovery, DiscoveryFile

from conftest import FakeProvider, due

GIB = 2**30
# Lines in each fake run log: more than any tail the log tests ask for.
LOG_LINES = 100
# Bytes a batch's log response may hold in all: well under one log, so every tail is cut.
BATCH_LOG_BYTES = 600
# How old the worker's saved reading of the machines is, in seconds: any age.
READING_AGE = 60


@pytest.mark.parametrize("shape,enabled", [("NvidiaTeslaT4", True), ("", False)])
def test_runtime_distinguishes_provider_accelerator_from_requested_gpu(setup, monkeypatch, shape, enabled):
    from types import SimpleNamespace

    client, backend, spec = setup
    job = client.submit(spec.model_copy(update={"gpu": True}))
    client.worker().tick()
    seen = []

    def read_metadata(method, request, ref):
        seen.append((method, ref))
        return SimpleNamespace(metadata=SimpleNamespace(enable_gpu=enabled, machine_shape=shape))

    monkeypatch.setattr(backend, "_kernels", read_metadata)
    result = client.agent().runtime(job.id)
    assert result["requested"] == {"gpu": True, "accelerator": None}
    assert result["provider"] == {"enable_gpu": enabled, "machine_shape": shape}
    assert seen == [("get_kernel", client.get(job.id).remote_ref)]
    assert len(backend.pushes) == 1


def test_request_replay_survives_restart_missing_source_and_completion(setup):
    client, backend, spec = setup
    agent = AgentClient(client)
    first = agent.submit([spec, spec], request_key="experiment-v1")
    client.worker().tick()
    assert len(backend.pushes) == 2
    for ref in backend.remote:
        backend.remote[ref]["state"] = "COMPLETE"
    for job in client.list():
        client.store.update(job.id, next_action_at=0)
    client.worker().tick()
    spec.source.unlink()
    restarted = Client(config=client.config, providers={"kaggle:tester": backend}).agent()
    replay = restarted.submit([spec, spec], request_key="experiment-v1")
    assert replay["batch_id"] == first["batch_id"] and replay["replayed"]
    assert replay["counts"] == {"succeeded": 2}
    assert all(j["downloads"] == "complete" for j in replay["jobs"])
    assert len(client.list()) == 2
    client.worker().tick()
    assert len(backend.pushes) == 2


def test_key_conflict_does_not_change_original_request(setup):
    client, _, spec = setup
    first = client.submit(spec, request_key="intent/1")
    with pytest.raises(ValueError, match="different request"):
        client.submit(spec.model_copy(update={"gpu": True}), request_key="intent/1")
    spec.source.write_text("print('changed code')")
    assert client.submit(spec, request_key="intent/1").snapshot == first.snapshot
    assert client.submit(spec, request_key="intent/2").snapshot != first.snapshot
    assert len(client.list()) == 2


def test_concurrent_replays_commit_one_batch(setup):
    client, backend, spec = setup
    barrier = Barrier(6)

    def submit(_):
        other = Client(config=client.config, providers={"kaggle:tester": backend})
        barrier.wait()
        return other.submit_batch([spec] * 3, request_key="parallel")

    with ThreadPoolExecutor(max_workers=6) as pool:
        batches = list(pool.map(submit, range(6)))
    assert len({b.id for b in batches}) == 1
    assert sum(not b.replayed for b in batches) == 1
    assert len(client.list()) == 3
    assert len({tuple(j.id for j in b.jobs) for b in batches}) == 1


def test_batch_snapshot_failure_is_atomic_and_key_remains_usable(setup, tmp_path):
    client, _, spec = setup
    missing = JobSpec(source=tmp_path / "missing.py")
    with pytest.raises((OSError, ValueError)):
        client.submit_batch([spec, missing], request_key="atomic")
    assert client.list() == []
    assert client.agent().changes()["cursor"] == 0
    missing.source.write_text("print(1)")
    batch = client.submit_batch([spec, missing], request_key="atomic")
    assert len(batch.jobs) == 2 and not batch.replayed


def test_batch_database_failure_rolls_back_receipt_jobs_and_events(setup, monkeypatch):
    client, _, spec = setup
    original = client.store._event
    calls = 0

    def failing(db, job, detail):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        original(db, job, detail)

    monkeypatch.setattr(client.store, "_event", failing)
    with pytest.raises(OSError, match="disk full"):
        client.submit_batch([spec] * 2, request_key="atomic")
    assert client.list() == []
    assert client.agent().changes()["cursor"] == 0
    monkeypatch.setattr(client.store, "_event", original)
    batch = client.submit_batch([spec] * 2, request_key="atomic")
    assert not batch.replayed and len(batch.jobs) == 2


def test_retry_is_idempotent_and_has_parent(setup):
    client, _, spec = setup
    job = client.submit(spec, request_key="original")
    agent = client.agent()
    with pytest.raises(ValueError, match="terminal or blocked"):
        agent.retry(job.id, request_key="retry")
    agent.cancel(job.id)
    assert agent.cancel(job.id)["jobs"][0]["state"] == "cancelled"
    first = agent.retry(job.id, request_key="retry")
    replay = agent.retry(job.id, request_key="retry")
    assert first["batch_id"] == replay["batch_id"] and replay["replayed"]
    assert first["jobs"][0]["parent_id"] == job.id
    assert len(client.list()) == 2
    with pytest.raises(ValueError, match="different request"):
        agent.retry(job.id, request_key="original")


def test_status_is_bounded_and_omits_manifests_and_settings(setup):
    client, _, spec = setup
    spec = spec.model_copy(update={"env": {"VALUE": "not-for-agent-output"}, "name": "n" * 10000})
    batch = client.submit_batch([spec] * 23)
    client.store.update(batch.jobs[3].id, state="failed", error="e" * 5000)
    agent = client.agent()
    page = agent.status(batch_id=batch.id, limit=7)
    assert page["counts"] == {"queued": 22, "failed": 1}
    assert page["total"] == 23 and len(page["jobs"]) == 7 and page["next_offset"] == 7
    ids = []
    offset = 0
    while offset is not None:
        page = agent.status(batch_id=batch.id, limit=7, offset=offset)
        ids.extend(j["id"] for j in page["jobs"])
        text = json.dumps(page)
        assert len(text) < 6000
        assert all(
            term not in text for term in ("not-for-agent-output", '"snapshot"', '"sha256"', '"source"')
        )
        offset = page["next_offset"]
    assert ids == [job.id for job in batch.jobs]
    filtered = agent.status([batch.jobs[3].id[:12]], states=["failed"])
    assert len(filtered["jobs"][0]["error"]) <= 400


def test_batch_pages_preserve_input_order_when_clock_moves_backwards(setup):
    client, _, spec = setup
    batch = client.submit_batch([spec] * 3)
    for index, job in enumerate(batch.jobs):
        client.store.update(job.id, created_at=100 - index)
        with client.store.connection() as db:
            db.execute("UPDATE jobs SET created=? WHERE id=?", (100 - index, job.id))
    page = client.agent().status(batch_id=batch.id)
    assert [j["id"] for j in page["jobs"]] == [j.id for j in batch.jobs]
    assert [j["batch_index"] for j in page["jobs"]] == [0, 1, 2]


def test_change_cursor_coalesces_paginates_and_ignores_poll_noise(setup):
    client, _, spec = setup
    batch = client.submit_batch([spec] * 5)
    agent = client.agent()
    for _ in range(3):
        for job in batch.jobs:
            client.store.update(job.id, next_action_at=456)
    first = agent.changes(limit=2)
    assert first["has_more"] and len(first["jobs"]) == 2
    seen = {j["id"] for j in first["jobs"]}
    cursor = first["cursor"]
    # A changed job can appear again between pages; it cannot be missed.
    changed_id = first["jobs"][0]["id"]
    client.store.update(changed_id, state="running")
    client.store.update(changed_id, state="failed", download_state="error", download_error="broken output")
    latest = {}
    while True:
        page = agent.changes(after=cursor, limit=2)
        assert page["cursor"] >= cursor
        cursor = page["cursor"]
        seen.update(j["id"] for j in page["jobs"])
        latest.update({j["id"]: j for j in page["jobs"]})
        if not page["has_more"]:
            break
    assert seen == {j.id for j in batch.jobs}
    assert latest[changed_id]["state"] == "failed"
    assert latest[changed_id]["download_error"] == "broken output"
    assert agent.changes(after=cursor)["jobs"] == []
    client.store.update(changed_id, download_error="different output error")
    assert len(agent.changes(after=cursor)["jobs"]) == 1
    with pytest.raises(ValueError, match="ahead"):
        agent.changes(after=10**9)


def test_filtered_cursor_advances_past_other_batches_without_losing_later_events(setup):
    client, _, spec = setup
    first = client.submit_batch([spec])
    other = client.submit_batch([spec])
    agent = client.agent()
    page = agent.changes(batch_id=first.id)
    assert [j["id"] for j in page["jobs"]] == [first.jobs[0].id]
    client.store.update(other.jobs[0].id, state="running")
    empty = agent.changes(after=page["cursor"], batch_id=first.id)
    assert not empty["jobs"] and empty["cursor"] > page["cursor"]
    client.store.update(first.jobs[0].id, state="running")
    assert agent.changes(after=empty["cursor"], batch_id=first.id)["jobs"][0]["state"] == "running"


def test_old_queue_migrates_and_legacy_events_are_visible(setup):
    client, _, spec = setup
    job = client.submit(spec)
    # Recreate the v1 schema around a real persisted record.
    with sqlite3.connect(client.store.db) as db:
        db.executescript(
            "DROP TABLE batch_jobs; DROP TABLE batches; UPDATE meta SET value='1' WHERE key='schema_version';"
        )
    migrated = Store(client.config.state_dir)
    assert migrated.get(job.id).snapshot == job.snapshot
    summary = Client(config=client.config).agent().changes()["jobs"][0]
    # A job from before batches is in none, so its summary names none (D-12).
    assert summary["id"] == job.id and "batch_id" not in summary and "batch_index" not in summary
    with migrated.connection() as db:
        assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "7"


def test_bounded_utf8_logs_are_cached_and_failed_refresh_keeps_old_copy(setup):
    client, backend, spec = setup
    # Without downloads there is no run.log to read, so the log is fetched and cached.
    job = client.submit(spec.model_copy(update={"auto_download": False}))
    client.worker().tick()
    backend.remote[client.get(job.id).remote_ref]["state"] = "COMPLETE"
    due(client, job.id)
    client.worker().tick()
    calls = []
    data = "".join(f"line {i}: Ελληνικά 🌍\n" for i in range(200))

    def logs(ref, follow=False):
        assert not follow
        calls.append(ref)
        yield data[:100]
        yield data[100:]

    backend.logs = logs
    agent = client.agent()
    result = agent.logs(job.id, tail=3, max_bytes=101)
    assert result["bytes"] <= 101 and len(result["text"].splitlines()) <= 3
    assert result["truncated"] and result["fetched"]
    assert result["text"].endswith("Ελληνικά 🌍\n")
    path = Path(result["path"])
    assert path.read_text() == data and path.stat().st_mode & 0o777 == 0o600
    assert not agent.logs(job.id)["fetched"] and len(calls) == 1

    def broken(*args, **kwargs):
        yield "partial replacement"
        raise RuntimeError("network failure")

    backend.logs = broken
    with pytest.raises(RuntimeError, match="network failure"):
        agent.logs(job.id, refresh=True)
    assert path.read_text() == data
    assert list(path.parent.iterdir()) == [path]


def test_d13_a_cached_log_is_dropped_once_run_log_is_downloaded(setup):
    client, backend, spec = setup
    job = client.submit(spec)
    client.worker().tick()
    backend.remote[client.get(job.id).remote_ref]["state"] = "COMPLETE"
    backend.download_error = RemoteError("offline")
    due(client, job.id)
    client.worker().tick()
    agent = client.agent()
    # Finished, but its download failed: the log is fetched into a private copy.
    copy = Path(agent.logs(job.id)["path"])
    assert copy.is_file() and client.get(job.id).download_state == "error"
    backend.download_error = None
    due(client, job.id)
    client.worker().tick()
    # The download saved run.log, so the worker dropped the copy, and reads make no remote call.
    assert not copy.exists()
    found = agent.logs(job.id)
    assert found["path"] == str(client.get(job.id).result_dir / "run.log") and not found["fetched"]
    # A refresh fetches into a copy again, and the next read drops it.
    assert agent.logs(job.id, refresh=True)["path"] == str(copy)
    assert agent.logs(job.id)["path"] == found["path"] and not copy.exists()


def test_d13_a_live_log_snapshot_is_reused_within_poll_seconds(setup):
    client, backend, spec = setup
    client.config.poll_seconds = 30
    job = client.submit(spec)
    client.worker().tick()
    agent = client.agent()
    first = agent.logs(job.id)
    assert first["live"] and first["fetched"] and backend.live_calls == 1
    backend.live_text = "epoch 1\nepoch 2\n"
    # The worker checks the run every poll_seconds; a snapshot that young is read again.
    again = agent.logs(job.id)
    assert again["live"] and not again["fetched"] and again["text"] == "epoch 1\n"
    assert backend.live_calls == 1
    refreshed = agent.logs(job.id, refresh=True)
    assert refreshed["fetched"] and refreshed["text"] == "epoch 1\nepoch 2\n" and backend.live_calls == 2
    old = time.time() - 30
    os.utime(first["path"], (old, old))
    backend.live_text += "epoch 3\n"
    assert agent.logs(job.id)["text"].endswith("epoch 3\n") and backend.live_calls == 3


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("status", {"limit": 101}),
        ("status", {"offset": -1}),
        ("status", {"states": ["bogus"]}),
        ("status", {"job_ids": "abc"}),
        ("changes", {"after": -1}),
        ("changes", {"limit": 0}),
        ("logs", {"job_id": "abc", "tail": 501}),
        ("logs", {"job_id": "abc", "max_bytes": 65537}),
        ("logs", {}),
        ("logs", {"job_id": "abc", "batch_id": "b"}),
        ("logs", {"batch_id": "b", "limit": 101}),
    ],
)
def test_agent_bounds_fail_before_remote_access(setup, method, kwargs):
    client, _, _ = setup
    with pytest.raises(ValueError):
        getattr(client.agent(), method)(**kwargs)


def test_cli_agent_batch_workflow_and_structured_errors(setup, tmp_path, monkeypatch):
    client, backend, spec = setup
    monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)
    config = tmp_path / "batch.yaml"
    config.write_text(
        "jobs:\n  - source: hello.py\n  - source: hello.py\n    gpu: true\n    internet: true\n"
    )
    runner = CliRunner()

    def command(args, code=0):
        result = runner.invoke(app, ["agent", *args])
        assert result.exit_code == code, (result.output, result.exception)
        return json.loads(result.stdout)

    preview = command(["submit", str(config), "--request-key", "cli", "--dry-run"])
    assert preview["total"] == 2 and preview["gpu_jobs"] == 1 and client.list() == []
    first = command(["submit", str(config), "--request-key", "cli"])
    assert first["total"] == 2 and not first["replayed"]
    assert command(["submit", str(config), "--request-key", "cli"])["replayed"]
    assert command(["status", "--batch", first["batch_id"]])["total"] == 2
    job_id = first["jobs"][0]["id"]
    assert command(["status", job_id[:12]])["total"] == 1
    command(["submit", str(config), "--request-key", "cli", "--cpu"], code=1)
    changed = command(["changes", "--batch", first["batch_id"], "--limit", "1"])
    assert changed["has_more"]
    client.worker().tick()
    assert len(backend.pushes) == 2
    running_log = command(["logs", job_id])
    assert running_log["text"] == "epoch 1\n" and running_log["live"]
    assert command(["cancel", job_id])["jobs"][0]["reason"] == "Cancellation requested on kaggle:tester"
    backend.cancel_error = ValueError("No session ID in this run's log yet")
    assert "No session ID" in command(["cancel", first["jobs"][1]["id"]], code=1)["error"]
    assert "error" in command(["status", "--limit", "101"], code=1)
    assert "error" in command(["changes", "--batch", "unknown"], code=1)
    assert "error" in command(["submit", str(config), "--request-key", "bad key"], code=1)
    assert len(client.list()) == 2


def test_core_submission_keys_are_optional_but_agent_keys_required(setup):
    client, _, spec = setup
    assert client.submit(spec).id != client.submit(spec).id
    with pytest.raises(ValueError, match="required"):
        client.agent().submit([spec], request_key=None)


def test_status_and_changes_are_local_only(setup):
    client, _, spec = setup
    client.submit(spec)
    client._backend = None
    agent = client.agent()
    assert agent.status()["total"] == 1
    assert agent.changes()["jobs"]
    assert client._backend is None


def test_status_lists_the_newest_jobs_first_but_a_batch_in_order(setup):
    client, _, spec = setup
    batch = client.submit_batch([spec.model_copy(update={"name": f"job{i}"}) for i in range(3)])
    latest = client.submit(spec.model_copy(update={"name": "latest"}))
    agent = client.agent()
    # A new conversation sees current work first, not the oldest page of a long-lived queue.
    first = agent.status(limit=2)
    assert [job["name"] for job in first["jobs"]] == ["latest", "job2"] and first["next_offset"] == 2
    assert [job["name"] for job in agent.status(limit=2, offset=2)["jobs"]] == ["job1", "job0"]
    assert [job["name"] for job in agent.status(batch_id=batch.id)["jobs"]] == ["job0", "job1", "job2"]
    assert agent.status([latest.id])["jobs"][0]["id"] == latest.id


def test_cli_reports_invalid_yaml_and_database_failures_as_json(setup, tmp_path, monkeypatch):
    client, _, _ = setup
    monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)
    broken = tmp_path / "broken.yaml"
    broken.write_text("jobs: [\n")
    runner = CliRunner()
    result = runner.invoke(app, ["agent", "submit", str(broken), "--request-key", "broken"])
    assert result.exit_code == 1 and json.loads(result.stdout)["error"]

    def locked(**kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(client.store, "page", locked)
    result = runner.invoke(app, ["agent", "status"])
    assert result.exit_code == 1 and json.loads(result.stdout)["error"] == "database is locked"


@pytest.mark.parametrize("agent_mode", [False, True])
def test_cpu_override_clears_gpu_accelerator(setup, tmp_path, monkeypatch, agent_mode):
    client, _, _ = setup
    monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)
    config = tmp_path / "gpu.yaml"
    config.write_text("source: hello.py\ngpu: true\naccelerator: NvidiaTeslaT4\n")
    command = ["agent"] if agent_mode else ["--json"]
    runner = CliRunner()
    result = runner.invoke(app, [*command, "submit", str(config), "--request-key", "cpu", "--cpu"])
    assert result.exit_code == 0, result.output
    job = client.list()[0]
    assert not job.spec.gpu and job.spec.accelerator is None
    result = runner.invoke(
        app,
        [
            *command,
            "submit",
            str(config),
            "--request-key",
            "contradiction",
            "--cpu",
            "--accelerator",
            "NvidiaTeslaT4",
        ],
    )
    assert result.exit_code != 0 and len(client.list()) == 1


def test_a_batch_is_cancelled_together_and_its_failed_jobs_rerun_together(setup):
    client, backend, spec = setup
    agent = AgentClient(client)
    batch = agent.submit([spec] * 3, request_key="three")
    ids = [job["id"] for job in batch["jobs"]]
    client.worker().tick()
    backend.remote[client.get(ids[0]).remote_ref]["state"] = "ERROR"
    due(client, ids[0])
    client.worker().tick()
    assert client.get(ids[0]).state == "failed"
    cancelled = agent.cancel(batch_id=batch["batch_id"])
    # The failed job stays failed; the two still queued remotely are asked to stop.
    assert cancelled["cancelled"] == 2 and "not_cancelled" not in cancelled
    rerun = agent.retry(batch_id=batch["batch_id"], states=["failed"], request_key="rerun-failed")
    assert rerun["total"] == 1 and rerun["jobs"][0]["parent_id"] == ids[0]
    assert agent.retry(batch_id=batch["batch_id"], states=["failed"], request_key="rerun-failed")["replayed"]
    with pytest.raises(ValueError, match="No job in the selection"):
        agent.retry(batch_id=batch["batch_id"], states=["blocked"], request_key="rerun-blocked")


def test_a_single_retry_key_from_before_bulk_retries_still_replays(setup):
    client, backend, spec = setup
    job = client.submit(spec)
    client.cancel(job.id)
    first = client.retry_batch(job.id, request_key="retry-once")
    assert client.retry_jobs([job.id], request_key="retry-once").id == first.id
    with pytest.raises(ValueError, match="different request"):
        client.retry_jobs([job.id, job.id], request_key="retry-once")


# Status schema 2, machines and batch logs (D-12) ------------------------------------------------


def test_d12_status_lists_shared_params_once_per_experiment(setup):
    client, _, spec = setup

    def job(name, **params):
        return spec.model_copy(update={"name": name, "params": params})

    sweep = [job("train", lr=0.1, amp=True, seed=seed) for seed in range(3)]
    # true and 1 differ as options (--amp alone, or --amp 1), so eval shares only its split.
    evals = [job("eval", amp=True, split="val"), job("eval", amp=1, split="val")]
    batch = client.submit_batch([*sweep, *evals, job("plot", dpi=300)])
    page = client.agent().status(batch_id=batch.id)
    assert page["schema_version"] == 2
    assert page["experiments"] == {
        "train": {"params": {"lr": 0.1, "amp": True}},
        "eval": {"params": {"split": "val"}},
    }
    # Each job keeps what differs; a lone job (plot) keeps all its own.
    own = [{"seed": 0}, {"seed": 1}, {"seed": 2}, {"amp": True}, {"amp": 1}, {"dpi": 300}]
    assert json.dumps([item.get("params") for item in page["jobs"]]) == json.dumps(own)
    for item, original in zip(page["jobs"], batch.jobs, strict=True):
        shared = page["experiments"].get(item["name"], {"params": {}})["params"]
        assert json.dumps(shared | item.get("params", {}), sort_keys=True) == json.dumps(
            original.spec.params, sort_keys=True
        )
        assert "outputs_ready" not in item


def test_d12_a_batch_is_named_once_per_response_and_its_jobs_by_position(setup):
    client, _, spec = setup
    first, second = client.submit_batch([spec] * 2), client.submit_batch([spec])
    agent = client.agent()
    page = agent.status(batch_id=first.id)
    assert page["batch_id"] == first.id
    assert [(item.get("batch_id"), item["batch_index"]) for item in page["jobs"]] == [(None, 0), (None, 1)]
    # Jobs of several batches each name theirs, and the response none.
    mixed = agent.status([first.jobs[1].id, second.jobs[0].id])
    assert "batch_id" not in mixed
    pairs = {(item["batch_id"], item["batch_index"]) for item in mixed["jobs"]}
    assert pairs == {(first.id, 1), (second.id, 0)}
    changed = agent.changes(batch_id=second.id)
    assert changed["batch_id"] == second.id and "batch_id" not in changed["jobs"][0]


def measured(store, account, machine):
    """Record a run on account whose usage carries machine as its profile."""
    finished = JobRecord(
        id=uuid.uuid4().hex,
        spec=JobSpec(source=Path("/work/train.py"), name="train"),
        snapshot={"source": {"digest": "earlier", "bytes": 1}, "inputs": {}, "single_file": True},
        account=account,
        result_dir=Path("/results"),
        state="succeeded",
        attempts=[Attempt(number=1, account=account, ref="run")],
    )
    store.record_usage(finished, 1, {"final": True, "phases": {"workload": 1.0}, "machine": machine})


def test_agent_machines_reports_each_ssh_machine_as_its_last_reading_found_it(tmp_path, monkeypatch):
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    ssh = [
        Account(provider="ssh", user=name, gpu_limit=2, ssh=SshSettings(host=name, username="me"))
        for name in ("lab", "down", "new")
    ]
    config = Config(accounts=[Account(user="tester"), *ssh], state_dir=tmp_path / "state", poll_seconds=1)
    lab, down, new = Machine(config.state_dir), FakeProvider(config.state_dir), Machine(config.state_dir)
    down.discovery_error = RemoteError("Cannot reach down.example")
    providers = {
        "kaggle:tester": FakeProvider(config.state_dir),
        "ssh:lab": lab,
        "ssh:down": down,
        "ssh:new": new,
    }
    client = Client(config=config, providers=providers)
    gpus = [
        dict(index=0, name="A100", memory_total=40 * GIB, memory_free=GIB, foreign=1, ours=False),
        dict(index=1, name="A100", memory_total=40 * GIB, memory_free=30 * GIB, foreign=None, ours=True),
    ]
    checked = time.time() - READING_AGE
    DiscoveryFile(config.state_dir).save(
        {
            "ssh:lab": Discovery(checked_at=checked, memory_available=12 * GIB, gpus=gpus),
            "ssh:down": Discovery(checked_at=checked, error="Cannot reach down.example"),
        }
    )
    # The machine itself, then a run's view that a job's limits shrank, on the same CPU.
    machine = dict(cpu_model="Xeon", cores=32, memory_bytes=64 * GIB, python="3.11.4")
    measured(client.store, "ssh:lab", machine)
    measured(client.store, "ssh:lab", machine | dict(cores=4.0, memory_bytes=8 * GIB, python="3.12.3"))
    found = client.agent().machines()
    assert [entry["account"] for entry in found["machines"]] == ["ssh:lab", "ssh:down", "ssh:new"]
    first, failed, unread = found["machines"]
    assert READING_AGE <= first.pop("checked_age_seconds") <= READING_AGE + 1
    assert first == {
        "account": "ssh:lab",
        "memory_available": 12 * GIB,
        "gpus": [
            dict(index=0, name="A100", memory_free=GIB, memory_total=40 * GIB, other_processes=1, ours=False),
            dict(
                index=1,
                name="A100",
                memory_free=30 * GIB,
                memory_total=40 * GIB,
                other_processes=None,
                ours=True,
            ),
        ],
        "profile": dict(cores=32, memory_bytes=64 * GIB, cpu_model="Xeon", python="3.12.3"),
    }
    assert failed["error"] == "Cannot reach down.example" and failed["profile"] is None
    assert unread == dict(
        account="ssh:new", checked_age_seconds=None, memory_available=None, gpus=[], profile=None
    )
    # Live, each machine is read now; Kaggle accounts are not asked.
    lab.memory_available = 2 * GIB
    live = client.agent().machines(live=True)["machines"]
    assert live[0]["memory_available"] == 2 * GIB and live[0]["checked_age_seconds"] == 0
    assert live[1]["error"] == "Cannot reach down.example"
    monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)
    result = CliRunner().invoke(app, ["agent", "machines"])
    assert result.exit_code == 0 and json.loads(result.stdout)["machines"][0]["account"] == "ssh:lab"


def test_agent_logs_of_a_batch_are_short_tails_bounded_in_total(setup, monkeypatch):
    client, backend, spec = setup
    fetched = []

    def logs(ref, follow=False):
        fetched.append(ref)
        yield "".join(f"{ref} line {i}\n" for i in range(LOG_LINES))

    backend.logs = logs
    batch = client.submit_batch([spec] * 3)
    done, failed, waiting = batch.jobs
    client.config.accounts[0].cpu_limit = 2  # The third job is never launched.
    client.worker().tick()
    backend.remote[client.get(done.id).remote_ref]["state"] = "COMPLETE"
    backend.remote[client.get(failed.id).remote_ref] = dict(state="ERROR", error="Traceback")
    for job in (done, failed):
        due(client, job.id)
    client.config.accounts[0].cpu_limit = 0
    client.worker().tick()
    downloaded = len(fetched)  # The downloads saved each run.log; reading it again needs no provider.
    agent = client.agent()
    found = agent.logs(batch_id=batch.id, max_bytes=BATCH_LOG_BYTES)
    assert found["batch_id"] == batch.id and "next_offset" not in found and len(fetched) == downloaded
    assert [(entry["id"], entry["state"]) for entry in found["jobs"]] == [
        (done.id, "succeeded"),
        (failed.id, "failed"),
        (waiting.id, "queued"),
    ]
    for entry in found["jobs"][:2]:
        assert entry["log"].endswith(f"line {LOG_LINES - 1}\n")
        assert len(entry["log"].encode()) <= BATCH_LOG_BYTES // 3
    assert found["jobs"][2] == dict(id=waiting.id, name=waiting.spec.name, state="queued", log=None)
    page = agent.logs(batch_id=batch.id, limit=2)
    assert len(page["jobs"]) == 2 and page["next_offset"] == 2
    monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)
    failures = ["agent", "logs", "--batch", batch.id, "--state", "failed", "--tail", "2"]
    [entry] = json.loads(CliRunner().invoke(app, failures).stdout)["jobs"]
    ref = client.get(failed.id).remote_ref
    assert entry["id"] == failed.id
    assert entry["log"] == f"{ref} line {LOG_LINES - 2}\n{ref} line {LOG_LINES - 1}\n"


def test_agent_logs_of_a_batch_take_no_live_snapshot_of_a_running_job_unless_refreshed(setup):
    """A snapshot can take 20 s on Kaggle, so a page of running jobs reads only saved copies."""
    client, backend, spec = setup
    backend.live_text = "progress\n"
    batch = client.submit_batch([spec])
    client.worker().tick()
    [job] = batch.jobs
    agent = client.agent()
    [entry] = agent.logs(batch_id=batch.id)["jobs"]
    assert entry["log"] is None and backend.live_calls == 0
    agent.logs(job.id)  # A single job's read takes the snapshot, and saves its copy.
    [entry] = agent.logs(batch_id=batch.id)["jobs"]
    assert entry["log"] == "progress\n" and "cached_at" in entry and backend.live_calls == 1
    agent.logs(batch_id=batch.id, refresh=True)
    assert backend.live_calls == 2

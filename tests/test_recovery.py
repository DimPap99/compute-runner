"""Why runs end, what they measured, and recovering runs whose machine was lost (D-4, D-10)."""

import json
import sqlite3

import pytest

from compute_runner.history import UsageHistory
from compute_runner.providers import RemoteError
from compute_runner.store import Store

from conftest import checkpoints, due

# A run's usage record as runtime.Usage writes it (kgr/usage.json); the figures are arbitrary,
# chosen so that every sum the queue makes is distinct.
USAGE = {
    "schema_version": 1,
    "final": True,
    "method": "cgroup",
    "seconds": 812.4,
    "phases": {"start": 1.2, "install": 40.1, "restore": 3.0, "workload": 768.1},
    "workload_started": True,
    "cpu_seconds": 2950.0,
    "mean_cores": 3.63,
    "peak_cores": 7.9,
    "memory_peak_bytes": 3221225472,
    "charged_peak_bytes": 4000000000,
    "oom_kills": 0,
    "gpus": [
        {"index": "0", "name": "NVIDIA A100", "memory_peak_bytes": 1000, "mean_utilisation": 71.5},
        {"index": "1", "name": "NVIDIA A100", "memory_peak_bytes": 234, "mean_utilisation": 12.0},
    ],
    "limits": {"memory_bytes": 8589934592, "cores": 4.0, "enforced": True},
    "machine": {"cpu_model": "AMD Ryzen 9 9950X", "cores": 32, "memory_bytes": 31000000000},
    "series": [[0.0, 0.1, 52000000, 0], [5.0, 3.9, 1200000000, 0]],
}


def end(client, backend, job_id, *, state="ERROR", poll_only=False, **status):
    """Give the job's run a state on the backend, with status keys (error, cause,
    workload_started), and let the worker see it: one poll, or a whole cycle."""
    worker = client.worker()
    job = client.get(job_id)
    backend.remote[job.remote_ref] = dict(error=None) | status | dict(state=state)
    due(client, job_id)
    if poll_only:
        worker.poller.poll(client.get(job_id))
    else:
        worker.tick()
    return client.get(job_id)


def lose(client, backend, job_id, *, started, **options):
    """The machine lost the run: its supervisor died, before or after its workload started."""
    error = "The run stopped without recording a result"
    return end(client, backend, job_id, error=error, cause="lost", workload_started=started, **options)


def test_d10_a_run_lost_before_its_workload_started_is_launched_again(setup):
    client, backend, spec = setup
    job = client.submit(spec)
    client.worker().tick()
    for lost in (1, 2):
        job = lose(client, backend, job.id, started=False, poll_only=True)
        assert job.state == "queued" and job.remote_ref is None
        assert job.wait_reason.endswith(f"launching again ({lost} of 2)")
        # Its run no longer holds a slot (see Capacity.used).
        assert not job.outstanding and job.attempts[-1].state == job.attempts[-1].cause == "lost"
        client.worker().tick()
        job = client.get(job.id)
        assert job.state == "remote_queued" and len(backend.pushes) == lost + 1
        assert job.attempts[-1].number == lost + 1 and job.attempts[-1].accepted_at is not None
    job = lose(client, backend, job.id, started=False)
    assert job.state == "failed" and job.attempts[-1].cause == "lost" and len(backend.pushes) == 3
    assert client.agent().status([job.id])["jobs"][0]["cause"] == "lost"


def test_d10_a_relaunched_job_does_not_return_to_an_account_that_lost_its_run(two_accounts):
    client, home, other, spec = two_accounts
    client.config.failover = "auto"
    job = client.submit(spec)
    client.worker().tick()
    home.discovery_error = RemoteError("offline")
    job = lose(client, home, job.id, started=False)
    assert job.account == "kaggle:other" and job.state == "remote_queued" and len(other.pushes) == 1
    home.discovery_error, other.discovery_error = None, RemoteError("offline")
    job = lose(client, other, job.id, started=False)
    assert job.account == "kaggle:other" and job.state == "queued" and len(home.pushes) == 1


@pytest.mark.parametrize("started", [True, None])
def test_d10_a_run_lost_after_its_workload_started_fails_with_cause_lost(setup, started):
    client, backend, spec = setup
    job = client.submit(spec)
    client.worker().tick()
    running = end(client, backend, job.id, state="RUNNING").attempts[-1]
    # None: the machine could not tell, so the workload may have run, and is not repeated.
    job = lose(client, backend, job.id, started=started)
    assert job.state == "failed" and len(backend.pushes) == 1
    [attempt] = job.attempts
    assert attempt.state == "accepted" and attempt.cause == "lost" and job.download_state == "complete"
    assert attempt.accepted_at <= attempt.running_at == running.running_at <= attempt.finished_at
    assert json.loads((job.result_dir / "job.json").read_text())["attempts"][0]["cause"] == "lost"
    # auto_continue is off by default: the user decides.
    assert len(client.list()) == 1


def test_d10_auto_continue_resumes_only_resumable_jobs(setup):
    client, backend, spec = setup
    client.config.auto_continue = True
    backend.output_files = {}  # No checkpoint to resume from.
    plain = client.submit(spec)
    client.worker().tick()
    lose(client, backend, plain.id, started=True)
    assert [job.id for job in client.list()] == [plain.id]

    def continuation_of(job):
        return [found for found in client.list() if found.parent_id == job.id]

    checkpoints(backend)
    failed = client.submit(spec)
    client.worker().tick()
    end(client, backend, failed.id, cause="workload")
    assert continuation_of(failed) == []  # Only lost runs continue by themselves.

    trained = client.submit(spec)
    client.worker().tick()
    lose(client, backend, trained.id, started=True)
    [first] = continuation_of(trained)
    assert first.spec.args == ["--resume", "required"]
    # Asked again, as after a worker restart, it replays the same continuation.
    assert client.reruns.continue_lost(trained.id).id == first.id

    # A continuation lost after saving a newer checkpoint continues from it...
    checkpoints(backend, step=20)
    client.worker().tick()
    lose(client, backend, first.id, started=True)
    [second] = continuation_of(first)
    # ...but one lost before saving another would resume where it did: no progress, no loop.
    client.worker().tick()
    lose(client, backend, second.id, started=True)
    assert continuation_of(second) == []
    with pytest.raises(ValueError, match="no checkpoint since"):
        client.reruns.continue_lost(second.id)


def test_a_downloaded_usage_record_reaches_the_run_folder_and_the_queue_whatever_the_patterns(
    setup, monkeypatch
):
    client, backend, spec = setup

    def unavailable(ref):
        raise ValueError("Runtime diagnostics are not available")  # As on SSH machines.

    monkeypatch.setattr(backend, "runtime", unavailable)
    backend.output_files = {
        "outputs/result.json": "{}",
        "kgr/usage.json": json.dumps(USAGE),
        "kgr/phases": "workload 1.0\n",
    }
    job = client.submit(spec.model_copy(update={"output_patterns": ["outputs/*.txt"]}))
    client.worker().tick()
    job = end(client, backend, job.id, state="COMPLETE")
    assert json.loads((job.result_dir / "usage.json").read_text()) == USAGE
    assert not (job.result_dir / "outputs").exists() and not (job.result_dir / "working").exists()
    [row] = client.history.usage(job.id)
    assert row["attempt"] == 1 and row["state"] == "succeeded" and row["cause"] is None
    assert (row["seconds"], row["setup_seconds"], row["cpu_seconds"]) == (768.1, 1.2 + 40.1 + 3.0, 2950.0)
    assert (row["memory_peak"], row["gpu_memory_peak"]) == (3221225472, 1234)
    assert row["method"] == "cgroup" and row["limits"]["enforced"] and row["machine"] == USAGE["machine"]
    assert "series" not in row
    assert json.loads((job.result_dir / "job.json").read_text())["usage"] == [row]
    assert client.agent().runtime(job.id)["usage"] == [row]
    # Summaries stay slim: the figures are in one-job views only.
    assert "memory_peak" not in json.dumps(client.agent().status([job.id]))


@pytest.mark.parametrize(
    "usage, cause",
    [
        ({"oom_kills": 1, "workload_started": True}, "out_of_memory"),
        ({"oom_kills": 0, "workload_started": False}, "setup"),
        ({"oom_kills": None, "workload_started": True}, "workload"),
    ],
)
def test_d10_a_failed_runs_cause_comes_from_its_usage_where_the_provider_gives_none(setup, usage, cause):
    client, backend, spec = setup
    backend.output_files = {"kgr/usage.json": json.dumps(USAGE | usage)}
    job = client.submit(spec)
    client.worker().tick()
    job = end(client, backend, job.id)
    assert job.attempts[-1].cause == cause and client.history.usage(job.id)[0]["cause"] == cause


def test_an_unreadable_usage_record_does_not_stop_outputs_from_being_collected(setup):
    client, backend, spec = setup
    backend.output_files = {"outputs/result.json": "{}", "kgr/usage.json": '["not", "a", "record"]'}
    job = client.submit(spec)
    client.worker().tick()
    job = end(client, backend, job.id, state="COMPLETE")
    assert job.download_state == "complete" and client.history.usage(job.id) == []
    backend.output_files["kgr/usage.json"] = json.dumps(
        USAGE | {"phases": "?", "gpus": 3, "cpu_seconds": "x"}
    )
    other = client.submit(spec)
    client.worker().tick()
    end(client, backend, other.id, state="COMPLETE")
    [row] = client.history.usage(other.id)
    assert (row["seconds"], row["setup_seconds"], row["cpu_seconds"], row["gpu_memory_peak"]) == (None,) * 4


def test_d4_usage_rows_survive_job_record_cleanup(setup):
    client, backend, spec = setup
    backend.output_files = {"kgr/usage.json": json.dumps(USAGE)}
    jobs = client.submit_many([spec, spec])
    client.worker().tick()
    for job in jobs:
        end(client, backend, job.id, state="COMPLETE")
    rows = client.history.usage(jobs[0].id)
    assert client.store.forget([job.id for job in jobs]) == [job.id for job in jobs]
    assert client.history.usage(jobs[0].id) == rows and len(client.history.usage(jobs[1].id)) == 1
    with sqlite3.connect(client.store.db) as db:
        # Both ran on one machine, kept once.
        assert db.execute("SELECT COUNT(*) FROM machines").fetchone() == (1,)


def test_d4_a_schema_5_queue_gains_the_usage_tables_and_a_newer_one_is_refused(setup):
    client, _, spec = setup
    job = client.submit(spec)
    with sqlite3.connect(client.store.db) as db:
        db.executescript(
            "DROP TABLE usage; DROP TABLE machines; DROP TABLE uploads; "
            "UPDATE meta SET value='5' WHERE key='schema_version';"
        )
    store = Store(client.config.state_dir)
    assert store.get(job.id).id == job.id and UsageHistory(store).usage(job.id) == []
    assert store.meta("schema_version") == "7"
    with sqlite3.connect(store.db) as db:
        db.execute("UPDATE meta SET value='8' WHERE key='schema_version'")
    with pytest.raises(RuntimeError, match="Unsupported state schema 8"):
        Store(client.config.state_dir)

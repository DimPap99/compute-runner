"""Estimates of run time, setup, upload and peak memory from the usage history (D-5)."""

import itertools
import math
import sqlite3
import time
from functools import partial
from types import SimpleNamespace

import pytest

from compute_runner import Account, Config
from compute_runner.estimates import RECENT, Estimator, time_factors
from compute_runner.history import UsageHistory
from compute_runner.models import Attempt, JobRecord
from compute_runner.providers import RemoteError
from compute_runner.store import Store
from compute_runner.worker import preparation

from conftest import due, record_run, workload_job

A, B, C = "kaggle:a", "kaggle:b", "kaggle:c"
# Three runs 10 s apart: mean 110 s, sample standard deviation exactly 10 s.
SPREAD = (100.0, 110.0, 120.0)
# Two runs 20 s apart: mean 110 s, sample standard deviation 10·√2 s.
PAIR = (100.0, 120.0)
# The worker's clock in the remaining-time tests; any time after the history was recorded.
NOW = 2_000_000_000.0
# Setup phases and provider start delays of recorded runs, distinct so their sums are told apart.
INSTALL, DELAY = 20.0, 10.0
# A bundle size in bytes, and the seconds a timed upload of it took: 10 MB/s.
SIZE, UPLOAD_SECONDS = 100_000_000, 10.0
# How long each fake bundle call takes on the Preparer's clock; two calls make a timed upload.
CALL_SECONDS = 3.0
MIB, GIB = 2**20, 2**30


@pytest.fixture
def config(tmp_path):
    return Config(accounts=[Account(user=user) for user in "abc"], state_dir=tmp_path / "state")


@pytest.fixture
def history(config):
    return UsageHistory(Store(config.state_dir))


# A job of a single-file workload on A, whose source bundle is SIZE bytes.
job = partial(workload_job, A, size=SIZE)


def test_d5_the_interval_is_k_sample_deviations_around_the_mean(history, config):
    for seconds in SPREAD:
        record_run(history, A, seconds)
    found = Estimator(history, config).estimate(job(), A)
    k = math.sqrt(10)  # 1 − 1/k² = 0.9
    assert (found.seconds, found.low, found.high) == pytest.approx((110, 110 - k * 10, 110 + k * 10))
    # Every category holds the same three runs; the tie goes to the most specific.
    assert (found.runs, found.category) == (3, "name+params+source+account")
    # The interval bounds one run, so it can be wide, but never below zero.
    for seconds in (10.0, 100.0):
        record_run(history, A, seconds, name="short")
    assert Estimator(history, config).estimate(job(name="short"), A).low == 0


def test_d5_estimate_prefers_the_narrowest_category(history, config):
    for seconds in (100.0, 300.0):
        record_run(history, A, seconds, source="s1")
    for seconds in (195.0, 200.0, 205.0):
        record_run(history, A, seconds, source="s2")
    found = Estimator(history, config).estimate(job(source="s1"), A)
    # Its own source's two runs spread 141 s; all five runs of its name and params spread 71 s.
    assert (found.category, found.runs, found.seconds) == ("name+params+account", 5, pytest.approx(200))


def test_d5_no_history_gives_no_estimate(history, config):
    assert Estimator(history, config).estimate(job(), A) is None
    record_run(history, A, 100.0)
    record_run(history, A, 100.0, state="failed")
    record_run(history, A, 100.0, final=False)
    record_run(history, A, None)
    record_run(history, A, 100.0, gpu=True)
    # One run of the job's kind is not a category: the others failed, were cut short, measured no
    # workload, or ran in the other pool.
    assert Estimator(history, config).estimate(job(), A) is None
    assert Estimator(history, config).estimate(job(gpu=True), A) is None


def test_d5_speed_ratio_moves_an_estimate_between_accounts(history, config):
    for account, seconds in ((A, 100.0), (A, 100.0), (B, 200.0), (B, 200.0)):
        record_run(history, account, seconds, name="probe")
    for seconds in PAIR:
        record_run(history, A, seconds, memory=MIB)
    estimator = Estimator(history, config)
    on_a, on_b, on_c = (estimator.estimate(job(), account) for account in (A, B, C))
    assert (on_a.category, on_a.seconds) == ("name+params+source+account", pytest.approx(110))
    # B took twice as long as A on the workload both ran, so A's runs count double there...
    assert (on_b.category, on_b.runs, on_b.seconds) == ("name+params", 2, pytest.approx(220))
    assert on_b.high - on_b.seconds == pytest.approx(2 * (on_a.high - on_a.seconds))
    # ...while memory does not scale.
    assert on_a.memory_peak == on_b.memory_peak == MIB
    # C shares no workload with them, so it counts as fast as their geometric mean.
    assert on_c.seconds == pytest.approx(110 * math.sqrt(2))


def test_d5_peak_memory_is_the_recent_maximum(history, config):
    record_run(history, A, 100.0, memory=1024 * MIB, gpu_memory=1024 * MIB)
    for size in range(1, RECENT + 1):
        record_run(history, A, 100.0, memory=size * MIB, gpu_memory=2 * size * MIB)
    found = Estimator(history, config).estimate(job(), A)
    # The oldest run's peak is past the newest RECENT.
    assert (found.runs, found.memory_peak, found.gpu_memory_peak) == (RECENT, RECENT * MIB, 2 * RECENT * MIB)


def test_d5_setup_is_the_recent_mean_of_setup_phases_and_start_delays(history, config):
    # The oldest run is not among the account's newest RECENT of the pool, so its setup is left out.
    record_run(history, A, 100.0, name="old", setup=1000.0, delay=1000.0)
    for index in range(RECENT):
        name, install, delay = ("train", 10.0, 4.0) if index % 2 else ("eval", 30.0, 6.0)
        record_run(history, A, 100.0, name=name, setup=install, delay=delay)
    record_run(history, A, 100.0, name="eval", setup=500.0, delay=500.0, gpu=True)
    estimator = Estimator(history, config)
    # Runs of every name on the account count, of the job's pool only: (10+30)/2 + (4+6)/2.
    assert estimator.estimate(job(), A).setup == pytest.approx(20 + 5)
    assert estimator.estimate(job(), B).setup == 0


def test_d5_upload_counts_only_the_bundles_an_account_lacks(history, config):
    for seconds in SPREAD:
        record_run(history, A, seconds)
    inputs = {"data": {"digest": "data", "bytes": SIZE // 2}, "old": {"digest": "old", "bytes": SIZE // 4}}
    single = job()
    project = single.model_copy(
        update={"snapshot": single.snapshot | {"single_file": False, "inputs": inputs}}
    )
    assert Estimator(history, config).estimate(project, A).upload == 0  # No upload was ever timed.
    history.record_upload(A, "src", bytes=SIZE, seconds=UPLOAD_SECONDS)
    # Calls that found a bundle present time no transfer, and keep the timed one.
    history.record_upload(A, "old", bytes=SIZE // 4, seconds=0.2)
    history.record_upload(A, "src", bytes=SIZE, seconds=0.1)
    # An account no longer configured says nothing about the links in use.
    history.record_upload("kaggle:gone", "x", bytes=100 * SIZE, seconds=1.0)
    estimator = Estimator(history, config)
    rate = SIZE / UPLOAD_SECONDS
    assert estimator.estimate(project, A).upload == pytest.approx(SIZE / 2 / rate)
    # B never uploaded, so it lacks every bundle and takes the configured accounts' median rate.
    assert estimator.estimate(project, B).upload == pytest.approx((SIZE + SIZE / 2 + SIZE / 4) / rate)


def test_d5_the_preparer_records_how_long_each_bundle_took_to_upload(setup, tmp_path, monkeypatch):
    client, backend, spec = setup
    clock = itertools.count(step=CALL_SECONDS)
    monkeypatch.setattr(preparation, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock)))
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.csv").write_text("a,b\n1,2\n")
    submitted = client.submit(spec.model_copy(update={"inputs": {"data": data}}))
    [bundle] = submitted.snapshot["inputs"].values()
    worker = client.worker()
    backend.upload_ready = False  # As Kaggle: the first call uploads, a later one gets the reference.
    worker.tick()
    assert client.history.uploaded(submitted.account, [bundle["digest"]]) == set()
    backend.upload_ready = True
    due(client, submitted.id)
    worker.tick()
    assert client.get(submitted.id).state == "remote_queued"
    assert client.history.uploaded(submitted.account, [bundle["digest"]]) == {bundle["digest"]}
    assert client.history.upload_rates(RECENT) == {
        submitted.account: pytest.approx(bundle["bytes"] / (2 * CALL_SECONDS))
    }


def test_d5_an_upload_cut_off_and_resumed_counts_the_time_of_both_calls(setup, tmp_path, monkeypatch):
    """The resumed call sends only what the first did not (D-11), so the rate needs both calls' time."""
    client, backend, spec = setup
    clock = itertools.count(step=CALL_SECONDS)
    monkeypatch.setattr(preparation, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock)))
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.csv").write_text("a,b\n1,2\n")
    submitted = client.submit(spec.model_copy(update={"inputs": {"data": data}}))
    [bundle] = submitted.snapshot["inputs"].values()
    upload, calls = backend.ensure_bundle, []

    def cut_off_once(found):
        calls.append(found["digest"])
        if len(calls) == 1:
            raise RemoteError("Uploading bundle failed: connection reset")
        return upload(found)

    monkeypatch.setattr(backend, "ensure_bundle", cut_off_once)
    worker = client.worker()
    worker.tick()
    assert client.get(submitted.id).state == "preparing"
    due(client, submitted.id)
    worker.tick()
    assert client.get(submitted.id).state == "remote_queued"
    assert client.history.upload_rates(RECENT) == {
        submitted.account: pytest.approx(bundle["bytes"] / (2 * CALL_SECONDS))
    }


def active(*, started=None, accepted=None, running=None, **workload) -> JobRecord:
    """A job whose run the worker saw submitted, accepted and running at these times."""
    attempt = Attempt(
        number=1,
        account=A,
        ref="run",
        started_at=started or accepted,
        accepted_at=accepted,
        running_at=running,
    )
    return job(state="running" if running else "remote_queued", attempts=[attempt], **workload)


def test_d5_a_job_not_yet_running_has_its_setup_and_run_ahead(history, config):
    for seconds in PAIR:
        record_run(history, A, seconds, setup=INSTALL, delay=DELAY)
    estimator = Estimator(history, config)
    ahead = INSTALL + DELAY + 110
    assert estimator.remaining(active(accepted=NOW - 10), NOW) == pytest.approx(ahead - 10)
    assert estimator.remaining(active(started=NOW - 10), NOW) == pytest.approx(ahead - 10)
    # Overdue in the provider's queue: outlived, it is expected to take as long again, never 0.
    assert estimator.remaining(active(accepted=NOW - 10 * ahead), NOW) == pytest.approx(10 * ahead)
    assert estimator.remaining(active(accepted=NOW, name="other"), NOW) is None


def test_d5_a_running_jobs_remaining_time_is_raised_once_it_outlives_its_estimate(history, config):
    for seconds in PAIR:
        record_run(history, A, seconds)
    estimator = Estimator(history, config)
    high = estimator.estimate(job(), A).high

    def remaining(ran_for):
        return estimator.remaining(active(accepted=NOW - ran_for - 1, running=NOW - ran_for), NOW)

    assert remaining(40) == pytest.approx(110 - 40)
    assert remaining(150) == pytest.approx(high - 150)  # Past the mean, within the interval.
    assert remaining(2 * high) == pytest.approx(2 * high)  # Past the interval: as long again.


def test_d5_a_schema_6_queue_opens_as_7_with_upload_times_and_start_delays(history, config):
    finished = record_run(history, A, 100.0)
    with sqlite3.connect(history.store.db) as db:
        db.executescript(
            "DROP TABLE uploads; ALTER TABLE usage DROP COLUMN start_delay; "
            "UPDATE meta SET value='6' WHERE key='schema_version';"
        )
    history = UsageHistory(Store(config.state_dir))
    assert history.store.meta("schema_version") == "7"
    assert [row["seconds"] for row in history.usage(finished.id)] == [100.0]
    record_run(history, A, 100.0, delay=DELAY)
    history.record_upload(A, "src", bytes=SIZE, seconds=UPLOAD_SECONDS)
    assert history.uploaded(A, ["src", "other"]) == {"src"}
    # The row from before the upgrade has no start delay; the new one has.
    assert history.setup_times("cpu", RECENT) == {A: (None, pytest.approx(DELAY))}


def test_d5_each_group_of_accounts_without_a_common_workload_is_taken_as_average_speed():
    # Two linked pairs: a twice as slow as b; c three times as slow as d; no workload links them.
    factors = time_factors([{"a": 200.0, "b": 100.0}, {"c": 300.0, "d": 100.0}])
    assert factors["a"] / factors["b"] == pytest.approx(2) and factors["c"] / factors["d"] == pytest.approx(3)
    # Each group's geometric mean is 1, so neither group is faster than the other.
    assert factors["a"] * factors["b"] == pytest.approx(1) and factors["c"] * factors["d"] == pytest.approx(1)


def test_d5_a_previews_bundles_all_count_as_uploads_though_they_have_no_digest(history, config):
    for seconds in SPREAD:
        record_run(history, A, seconds)
    history.record_upload(A, "src", bytes=SIZE, seconds=UPLOAD_SECONDS)
    single = job()
    # As Client.draft makes a project's: sizes, but no digests until the files are snapshotted, so
    # even a source the account may hold (src) counts.
    inputs = {"data": {"digest": None, "bytes": SIZE // 2}, "more": {"digest": None, "bytes": SIZE // 4}}
    drafted = {"single_file": False, "source": {"digest": None, "bytes": SIZE}, "inputs": inputs}
    preview = single.model_copy(update={"snapshot": single.snapshot | drafted})
    upload = Estimator(history, config).estimate(preview, A).upload
    assert upload == pytest.approx((SIZE + SIZE / 2 + SIZE / 4) / (SIZE / UPLOAD_SECONDS))


def test_d6_machine_memory_is_the_most_any_run_on_the_account_could_use(history):
    # A run under a memory limit sees less than the machine; the machine still holds the most seen.
    for memory in (8 * GIB, 64 * GIB, 16 * GIB):
        record_run(history, A, None, machine={"memory_bytes": memory, "cores": 4})
    assert history.machine_memory() == {A: 64 * GIB}


def test_d6_machine_memory_is_that_of_the_machine_the_account_reaches_now(history):
    # The account's machine was replaced by a smaller one, of another CPU model.
    record_run(history, A, None, machine={"cpu_model": "Old", "memory_bytes": 64 * GIB, "cores": 32})
    for memory in (16 * GIB, 8 * GIB):
        record_run(history, A, None, machine={"cpu_model": "New", "memory_bytes": memory, "cores": 8})
    assert history.machine_memory() == {A: 16 * GIB}
    assert history.machine_profiles()[A] == dict(cpu_model="New", memory_bytes=16 * GIB, cores=8, python=None)

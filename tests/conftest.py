import hashlib
import json
import time
import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from compute_runner import Account, Client, Config, JobSpec
from compute_runner.cli import app
from compute_runner.files import atomic_write
from compute_runner.models import Attempt, JobRecord
from compute_runner.providers import RemoteError
from compute_runner.providers.kaggle import STATES, KaggleProvider


class FakeProvider(KaggleProvider):
    """A Kaggle account whose network calls are simulated; validation and staging are real."""

    def __init__(self, state_dir, user="tester"):
        super().__init__(Account(user=user), state_dir)
        self.remote = {}
        self.pushes = []
        self.external = {}
        self.uploads = []
        self.upload_ready = True
        self.gpu_seconds = 100000
        self.push_error = None
        self.on_push = None
        self.download_error = None
        self.download_calls = 0
        self.discovery_error = None
        self.output_files = {"outputs/result.json": '{"ok": true}'}
        self.live_text = "epoch 1\n"
        self.live_calls = 0
        self.cancelled = []
        self.cancel_error = None
        self.delete_queued = False
        # owner/slug datasets this account cannot read, and the files fetch_dataset returns.
        self.unreadable = set()
        self.dataset_files = {"train.csv": "a,b\n1,2\n"}
        self.fetched = []

    def active_runs(self):
        if self.discovery_error:
            raise self.discovery_error
        return dict(self.external)

    def quota(self):
        return {"gpu": {"available_seconds": self.gpu_seconds}, "refresh_at": None}

    def ensure_bundle(self, bundle):
        self.uploads.append(bundle["digest"])
        return f"{self.owner}/kgr-b-{bundle['digest'][:40]}/1" if self.upload_ready else None

    def resolve_dataset(self, ref):
        if "/".join(ref.split("/")[:2]) in self.unreadable:
            return None
        return ref if len(ref.split("/")) == 3 else ref + "/7"

    def fetch_dataset(self, ref, destination):
        self.fetched.append(ref)
        for name, text in self.dataset_files.items():
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            (destination / name).write_text(text)

    def push(self, folder, **options):
        metadata = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        self.pushes.append(metadata | options)
        if self.push_error:
            raise self.push_error
        self.remote[metadata["id"]] = dict(state="QUEUED", error=None)
        if self.on_push:
            self.on_push()
        return metadata["id"]

    def status(self, ref):
        """Tests set Kaggle's raw states in remote, and may add the cause and workload_started of SSH."""
        if ref not in self.remote:
            raise RemoteError("not found", "missing", definitive=True)
        raw = self.remote[ref]
        extra = {key: raw[key] for key in ("cause", "workload_started") if key in raw}
        return dict(state=STATES.get(raw["state"]), detail=raw["state"], error=raw["error"], **extra)

    def download(self, ref, sink):
        self.download_calls += 1
        if self.download_error:
            raise self.download_error
        # The same log logs() serves, as a provider's stored log is one.
        sink.log("".join(self.logs(ref)))
        # Remote names are relative to /kaggle/working, as on Kaggle.
        for name, text in self.output_files.items():
            if (target := sink.target(name)) is not None:
                atomic_write(target, text.encode())
                sink.saved(name, target, hashlib.sha256(text.encode()).hexdigest())

    def _logs(self, ref, follow=False):
        yield "example log\n"

    def cancel(self, ref, job_id):
        if self.cancel_error:
            raise self.cancel_error
        self.cancelled.append(ref)
        if self.remote[ref]["state"] == "QUEUED" and self.delete_queued:
            del self.remote[ref]
            return True
        self.remote[ref] = dict(state="CANCEL_REQUESTED", error=None)
        return False

    def _live_log(self, ref):
        self.live_calls += 1
        return self.live_text


class Machine(FakeProvider):
    """A fake account whose discovery also reads its machine (D-8): available memory, and GPUs as
    the SSH helper's JSON lists them (see GpuUse)."""

    def __init__(self, state_dir, user="tester"):
        super().__init__(state_dir, user)
        self.memory_available = None
        self.gpus = []

    def inventory(self):
        return self._inventory(self.active_runs(), memory_available=self.memory_available, gpus=self.gpus)


def make_config(tmp_path, *accounts, **options):
    """A configuration of quick timers with these accounts: Account objects, or Kaggle usernames."""
    return Config(
        accounts=[account if isinstance(account, Account) else Account(user=account) for account in accounts],
        state_dir=tmp_path / "state",
        poll_seconds=1,
        retry_seconds=1,
        reconcile_seconds=1,
        **options,
    )


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    """Every test's configuration and credentials files are in a folder of its own."""
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))


class Cli:
    """compute-runner commands run in this process, on a terminal 200 columns wide."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        monkeypatch.setenv("COLUMNS", "200")

    def use(self, client):
        """Run the commands on client instead of the one they would build."""
        self.monkeypatch.setattr("compute_runner.cli.Client", lambda **_: client)

    def __call__(self, *args, code=0, input=None, text=False):
        """A command's JSON answer (its last line of output), or with text its whole output. A
        failure other than an exit is raised, and the exit status must be code."""
        result = CliRunner().invoke(app, [str(arg) for arg in args], input=input)
        if result.exception and not isinstance(result.exception, SystemExit):
            raise result.exception
        assert result.exit_code == code, result.output
        return result.output if text else json.loads(result.stdout.splitlines()[-1])


@pytest.fixture
def cli(monkeypatch):
    return Cli(monkeypatch)


def _queue(tmp_path, *users):
    """A client on Kaggle accounts of these users, each served by a FakeProvider, and a JobSpec of a
    script: (client, each FakeProvider, spec)."""
    config = make_config(tmp_path, *users)
    backends = {f"kaggle:{user}": FakeProvider(config.state_dir, user) for user in users}
    script = tmp_path / "hello.py"
    script.write_text("print('hello')\n")
    return Client(config=config, providers=backends), *backends.values(), JobSpec(source=script)


@pytest.fixture
def setup(tmp_path):
    return _queue(tmp_path, "tester")


@pytest.fixture
def two_accounts(tmp_path):
    """Accounts kaggle:tester (default) and kaggle:other; set config.failover per test."""
    return _queue(tmp_path, "tester", "other")


def staged_launcher(backend, job):
    """Stage attempt 1 as the worker would; return the generated script launcher."""
    backend.stage(job, 1)
    return backend.state_dir / "jobs" / job.id / "attempt-1" / "workload.py"


def due(client, job_id):
    client.store.update(job_id, next_action_at=0, download_retry_at=0)


def finish(client, backend, state="COMPLETE", error=None):
    """End every run the backend holds in Kaggle's raw state, and let the worker see it."""
    for job in client.list():
        if job.remote_ref in backend.remote:
            backend.remote[job.remote_ref] = dict(state=state, error=error)
            due(client, job.id)
    client.worker().tick()


def finished_long_ago(client, job_id, days=30, downloads="complete"):
    old = time.time() - days * 86400
    client.store.update(job_id, state="succeeded", finished_at=old, download_state=downloads)


def workload_job(account, *, name="train", params=None, source="src", size=1, gpu=False, **record):
    """An unsaved JobRecord of a single-file workload on account, whose source bundle has digest
    source and size bytes; record sets its other fields."""
    return JobRecord(
        id=uuid.uuid4().hex,
        spec=JobSpec(source=Path("/work/train.py"), name=name, params=params or {}, gpu=gpu),
        snapshot={"source": {"digest": source, "bytes": size}, "inputs": {}, "single_file": True},
        account=account,
        result_dir=Path("/results"),
        **record,
    )


def record_run(
    history,
    account,
    seconds,
    *,
    setup=None,
    delay=None,
    memory=None,
    gpu_memory=None,
    machine=None,
    final=True,
    **workload,
) -> JobRecord:
    """Record one run of a workload_job on account as the worker does when its usage arrives, in
    history (a UsageHistory), and return its job.

    Its workload phase took seconds and its install phase setup; the provider started it delay
    seconds after accepting it; it peaked at memory bytes, and at gpu_memory bytes on one GPU;
    machine is its machine's profile. None leaves a figure out. workload sets the job's fields,
    such as name or state (succeeded unless given).
    """
    accepted = time.time()
    running = None if delay is None else accepted + delay
    attempt = Attempt(number=1, account=account, ref="run", accepted_at=accepted, running_at=running)
    finished = workload_job(account, attempts=[attempt], **{"state": "succeeded"} | workload)
    phases = {"workload": seconds, "install": setup}
    usage = {
        "final": final,
        "phases": {phase: value for phase, value in phases.items() if value is not None},
        "memory_peak_bytes": memory,
        "gpus": [{"index": 0, "memory_peak_bytes": gpu_memory}] if gpu_memory else [],
    }
    if machine:
        usage["machine"] = machine
    history.record_usage(finished, 1, usage)
    return finished


def checkpoints(backend, digest=None, step=10):
    """Make the backend's runs save checkpoints as the skill's helper does, the latest at step.

    digest replaces the checkpoint's SHA-256 in latest.json, to make it fail verification.
    """
    weights = f"weights at step {step}"
    backend.output_files = {
        "outputs/checkpoints/checkpoint-step-000000000005.pt": "older",
        f"outputs/checkpoints/checkpoint-step-{step:012d}.pt": weights,
        "outputs/checkpoints/latest.json": json.dumps(
            dict(
                schema_version=1,
                file=f"checkpoint-step-{step:012d}.pt",
                sha256=digest or hashlib.sha256(weights.encode()).hexdigest(),
                global_step=step,
            )
        ),
    }

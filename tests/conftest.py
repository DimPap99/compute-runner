import hashlib
import json
from pathlib import Path

import pytest

from compute_runner import Account, Client, Config, JobSpec
from compute_runner.providers import RemoteError
from compute_runner.providers.kaggle import STATES, KaggleProvider
from compute_runner.store import atomic_write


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
        return dict(ref=metadata["id"], version=1)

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

    def logs(self, ref, follow=False):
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

    def live_log(self, ref):
        self.live_calls += 1
        return self.live_text


def make_config(tmp_path, *users, **options):
    return Config(
        accounts=[Account(user=user) for user in users],
        state_dir=tmp_path / "state",
        poll_seconds=1,
        retry_seconds=1,
        reconcile_seconds=1,
        **options,
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    config = make_config(tmp_path, "tester")
    backend = FakeProvider(config.state_dir)
    client = Client(config=config, providers={"kaggle:tester": backend})
    script = tmp_path / "hello.py"
    script.write_text("print('hello')\n")
    return client, backend, JobSpec(source=script)


@pytest.fixture
def two_accounts(tmp_path, monkeypatch):
    """Accounts kaggle:tester (default) and kaggle:other; set config.failover per test."""
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    config = make_config(tmp_path, "tester", "other")
    home, other = FakeProvider(config.state_dir), FakeProvider(config.state_dir, "other")
    client = Client(config=config, providers={"kaggle:tester": home, "kaggle:other": other})
    script = tmp_path / "hello.py"
    script.write_text("print('hello')\n")
    return client, home, other, JobSpec(source=script)


def staged_launcher(backend, job):
    """Stage attempt 1 as the worker would; return the generated script launcher."""
    backend.stage(job, 1)
    return backend.state_dir / "jobs" / job.id / "attempt-1" / "workload.py"


def due(client, job_id):
    client.store.update(job_id, next_action_at=0, download_retry_at=0)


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

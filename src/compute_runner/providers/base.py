"""The contract between the queue and a compute provider, and what every adapter shares.

One provider instance serves one account. Adapters translate their service's identities,
states and errors into these shapes; the worker never sees provider-specific values.

Data follows one contract on every provider:

- Local inputs and copied datasets are content-addressed bundles. ensure_bundle() reuses one
  the account already holds and uploads it otherwise; bundles_for() says which a job needs.
- A provider dataset is attached directly when resolve_dataset() says the account can read it.
  If it cannot, the worker copies it from an account that can (fetch_dataset, then
  ensure_bundle) when the user allowed copying.
- The workload finds every input the same way: KGR_INPUT_<ALIAS> and KGR_INPUTS_JSON, set by
  the launch package that stage() builds. Workloads never use provider paths.
- download() hands each output to an OutputSink, which decides what to fetch and where it
  goes, so every provider fills the same run folder.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

from ..security import redact_secrets

if TYPE_CHECKING:
    from ..models import Account, JobRecord, JobSpec
    from ..results import OutputSink


def from_known_keys(cls, value: dict):
    """An instance of the dataclass cls from the keys of value that name its fields: others are
    left out, and fields value lacks take their defaults."""
    names = {item.name for item in fields(cls)}
    return cls(**{name: item for name, item in value.items() if name in names})


@dataclass(frozen=True)
class GpuUse:
    """One GPU the account's runs may use, as the SSH helper read it (D-8): its index and name, its
    total and free memory in bytes, foreign (how many other processes use it) and ours (a run of
    this runner holds it). None where that is unknown."""

    index: int
    name: str | None = None
    memory_total: int | None = None
    memory_free: int | None = None
    foreign: int | None = None
    ours: bool = False

    @classmethod
    def from_json(cls, value: dict) -> GpuUse:
        """A GPU as the helper's JSON or a saved discovery lists it; keys it lacks are unknown."""
        return from_known_keys(cls, value)

    @property
    def busy(self) -> bool:
        """Other processes use it while no run of this runner holds it. Unknown processes (foreign
        None) count as none, as before D-8."""
        return not self.ours and bool(self.foreign)

    @property
    def free(self) -> bool:
        """Neither a run of this runner nor, as far as is known, another process uses it."""
        return not (self.ours or self.foreign)

    def most_free_first(self) -> tuple[int, int]:
        """Sort key in the order a new run gets free GPUs: the most free memory first (unknown
        counts as none), then the lowest index."""
        return -(self.memory_free or 0), self.index


@dataclass
class Inventory:
    """What holds an account's capacity now, and its GPU time.

    runs maps each run holding a slot, by lowercase reference, to cpu, gpu or unknown.
    gpu_seconds is None when GPU time is not limited, and 0 when the account has none.
    """

    runs: dict[str, str] = field(default_factory=dict)
    gpu_seconds: float | None = None
    # When the provider next restores GPU time, as a Unix timestamp; None when it does not say.
    gpu_refresh_at: float | None = None
    # GPU models on the machine, where the provider can tell.
    devices: list[str] = field(default_factory=list)
    # Memory new work can use on the machine, in bytes, where the provider can tell (D-8).
    memory_available: int | None = None
    # Each GPU the account's runs may use, where the provider can tell (D-8). A new run gets a free
    # one, the first by GpuUse.most_free_first.
    gpus: list[GpuUse] = field(default_factory=list)


def busy_gpus(gpus: list[GpuUse]) -> int:
    """How many of these GPUs other processes use while no run of this runner holds them (GpuUse.busy)."""
    return sum(gpu.busy for gpu in gpus)


def other_processes(busy: int, total: int) -> str:
    """Why GPUs are taken, such as "1 of its 2 GPUs runs other processes"."""
    return f"{busy} of its {total} GPUs {'runs' if busy == 1 else 'run'} other processes"


@dataclass(frozen=True)
class Artifact:
    """Something this runner created on an account: a launch notebook or run folder, or a bundle.

    attempt is the attempt reference it belongs to (as JobRecord attempts record it), and digest
    the bundle digest it holds, or a prefix of it, so a cleanup can tell what still needs it.
    """

    kind: str
    name: str
    bytes: int | None = None
    modified_at: float | None = None
    attempt: str | None = None
    digest: str | None = None


class Provider(ABC):
    # What the front ends show for this kind of account, read from the class (providers.adapter):
    title: str  # Its name in messages, such as "Kaggle".
    secret_fields: frozenset[str]  # The fields its entry in the credentials file takes.
    reference_form: str  # How its dataset references look, for errors that ask to check one.
    gpu_time_limited: bool  # Whether it limits GPU time (quota), not only GPU slots.
    default_login: str  # Where its login comes from when no secret is saved.

    def __init__(self, account: Account, state_dir: Path, *, strict=False):
        self.account = account
        self.state_dir = state_dir
        self.strict = strict

    # Shared by every adapter ------------------------------------------------------------------

    def accepts(self, spec: JobSpec) -> bool:
        """Whether this provider can run the spec, by check(), which makes no remote call."""
        try:
            self.check(spec)
        except ValueError:
            return False
        return True

    def attempt_folder(self, job: JobRecord, number: int) -> Path:
        """Where an attempt's launch package is built, locally."""
        return self.state_dir / "jobs" / job.id / f"attempt-{number}"

    @staticmethod
    def launch_name(job: JobRecord, number: int) -> str:
        """kgr-NAME-JOBID-aN: unique per attempt, and readable on the provider."""
        name = re.sub(r"[^a-z0-9]+", "-", job.spec.name.lower())[:16].strip("-") or "workload"
        return f"kgr-{name}-{job.id[:12]}-a{number}"

    @staticmethod
    def bundled_inputs(job: JobRecord) -> list[tuple[str, dict]]:
        """(alias, bundle) for inputs that travel as bundles: local inputs, then dataset copies."""
        bundles = job.bundles().items()
        return [(key.removeprefix("input:"), bundle) for key, bundle in bundles if key != "source"]

    @staticmethod
    def attached_inputs(job: JobRecord) -> dict[str, str]:
        """{alias: dataset reference pinned in upload_refs} for inputs attached directly: provider
        datasets that were not copied. A launch package lists them after bundled_inputs."""
        return {
            alias: job.upload_refs["input:" + alias]
            for alias in job.spec.dataset_inputs()
            if alias not in job.transfers
        }

    def bundles_for(self, job: JobRecord) -> dict[str, dict]:
        """Local bundles to make available before launch, by upload key: inputs, and a project's
        source. Dataset copies are made available as their datasets are attached (see
        worker.datasets)."""
        return job.bundles(uploads=True, copies=False)

    def inventory(self) -> Inventory:
        """The runs holding the account's slots and its GPU time, read now."""
        return self._inventory(self.active_runs())

    def _inventory(self, runs: dict[str, str], *, gpus: list[dict] = (), **machine) -> Inventory:
        """An Inventory of runs ({ref: cpu|gpu|unknown}) with the account's GPU time, and what an adapter
        read of the machine (Inventory's other fields; gpus as JSON, see GpuUse.from_json)."""
        quota = self.quota()
        gpu = quota.get("gpu")
        return Inventory(
            {ref.lower(): kind for ref, kind in runs.items()},
            gpu["available_seconds"] if gpu else 0,
            quota.get("refresh_at"),
            gpus=[GpuUse.from_json(found) for found in gpus],
            **machine,
        )

    def diagnose(self) -> dict:
        """What doctor reports for the account: quota, active runs, and any warning."""
        return dict(quota=self.quota(), active_runs=self.active_runs())

    def logs(self, ref: str, *, follow: bool = False) -> Iterator[str]:
        """The stored log of a finished run, or a stream with follow=True, redacted."""
        for text in self._logs(ref, follow=follow):
            yield redact_secrets(text, strict=self.strict)

    def live_log(self, ref: str) -> str:
        """A bounded snapshot of an unfinished run's log, redacted."""
        return redact_secrets(self._live_log(ref), strict=self.strict)

    def runtime(self, ref: str) -> dict:
        """The resources the provider saved for a run, beside its session status."""
        raise ValueError(f"Runtime diagnostics are not available for {self.account.provider} accounts")

    def input_status(self, job: JobRecord) -> list[dict]:
        """What the provider reports about each input a job attaches; never uploads."""
        raise ValueError(f"Input diagnostics are not available for {self.account.provider} accounts")

    def artifacts(self) -> list[Artifact]:
        """What this runner created on the account."""
        return []

    def delete_artifact(self, artifact: Artifact) -> None:
        raise ValueError(f"{self.account.provider} accounts cannot delete {artifact.kind}s")

    # Each adapter's own -----------------------------------------------------------------------

    @abstractmethod
    def check(self, spec: JobSpec) -> None:
        """Raise ValueError if this provider cannot run the specification."""

    @abstractmethod
    def url(self, ref: str) -> str | None: ...

    @abstractmethod
    def ensure_bundle(self, bundle: dict) -> str | None:
        """Make a content-addressed local bundle available to runs; None while it is still processing."""

    @abstractmethod
    def resolve_dataset(self, ref: str) -> str | None:
        """Pin a dataset this account can read to an immutable version; None if it cannot read it.

        None also covers a dataset or pinned version that does not exist. Every call checks
        access, even for a pinned reference, so the worker can ask any account.
        Raise RemoteError for failures that say nothing about access.
        """

    @abstractmethod
    def fetch_dataset(self, ref: str, destination: Path) -> None:
        """Download a dataset this account can read, as plain files, into an empty folder."""

    @abstractmethod
    def stage(self, job: JobRecord, number: int) -> str:
        """Build attempt number's launch package locally and return its remote reference.

        No remote calls. The reference is deterministic, so status() can find the run
        even when submit() is interrupted. The package exposes each input alias as
        KGR_INPUT_<ALIAS>: bundles by job.upload_refs["input:ALIAS"], verified against their
        digest (from job.snapshot["inputs"] or job.transfers), and datasets attached directly.
        """

    @abstractmethod
    def submit(self, job: JobRecord) -> None:
        """Launch the staged job.attempts[-1].

        Raise RemoteError. definitive=True asserts that nothing was launched.
        """

    @abstractmethod
    def status(self, ref: str) -> dict:
        """{"state": ..., "detail": raw provider state, "error": str | None}.

        state is queued, running, cancelling, succeeded, failed or cancelled; None if unrecognized.
        A provider that knows why a run ended adds the optional keys "cause" (see models.Cause)
        and "workload_started" (bool), which decide whether a lost run may launch again (D-10).
        """

    @abstractmethod
    def cancel(self, ref: str, job_id: str) -> bool:
        """Stop a run. True when it was removed before it started, so it is cancelled now;
        False when a stop was requested and polling reports the outcome."""

    @abstractmethod
    def active_runs(self) -> dict[str, str]:
        """Runs holding this account's capacity, including ones started elsewhere: {ref: cpu|gpu|unknown}."""

    @abstractmethod
    def quota(self) -> dict:
        """{"gpu": {"available_seconds": ...} or None, "refresh_at": timestamp or None, ...}

        gpu None means no GPU time is available; available_seconds None means GPU time is not limited.
        """

    @abstractmethod
    def _logs(self, ref: str, *, follow: bool = False) -> Iterator[str]:
        """The stored log of a finished run, or a stream with follow=True; logs() redacts it."""

    @abstractmethod
    def _live_log(self, ref: str) -> str:
        """A bounded snapshot of an unfinished run's log; live_log() redacts it."""

    @abstractmethod
    def download(self, ref: str, sink: OutputSink) -> None:
        """Give sink the run's log (sink.log) and its output files.

        For each file, ask sink.target(name) for a path (None: skip it), write the bytes there
        atomically, then call sink.saved(name, path, sha256).
        """

"""Each account's slots: what holds them, what the worker last discovered, and who may start now.

The worker's admission rules live here once. The worker asks obstacle() before a launch, and
admission() for the job it is about to start. Read views ask free(): the slots a new run could take
now by the account's limits, the runs holding them and its GPU time, as obstacle() counts them. A
free slot can still hold a particular job back, for the machine's memory or GPU memory
(admission()), or, with placement "estimate", for a faster slot elsewhere (see placement.py).
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

from ..models import Config, JobRecord, Pool
from ..providers import Inventory, safe_message
from ..providers.base import GpuUse, busy_gpus, other_processes
from ..store import atomic_json
from .context import Component

if TYPE_CHECKING:
    from ..estimates import Estimator

# Each account's last Discovery, written by the worker for local readers.
DISCOVERY = "accounts.json"
POOLS: tuple[Pool, ...] = ("cpu", "gpu")
# A job waits while the machine's available memory is below this many times its estimated peak
# (D-8, "Small points decided in the session").
MEMORY_MARGIN = 1.2


def waiting_for_capacity(account: str, pool: Pool) -> str:
    return f"Waiting for {pool.upper()} capacity on {account}"


def queued_behind_admission(account: str) -> str:
    return f"Queued behind a job waiting for memory on {account}"


def gib(size: float) -> str:
    return f"{max(0.0, size) / 2**30:.1f} GiB"


@dataclass
class Discovery:
    """What the worker last learned about one account's remote capacity (see providers.Inventory)."""

    runs: dict = field(default_factory=dict)
    checked_at: float | None = None
    error: str | None = None
    retry_at: float = 0
    gpu_seconds: float | None = None
    gpu_refresh_at: float | None = None
    devices: list = field(default_factory=list)
    memory_available: int | None = None
    gpus: list[GpuUse] = field(default_factory=list)

    @classmethod
    def from_json(cls, value) -> Discovery:
        """A saved discovery; fields it lacks, as older workers saved them, take their defaults."""
        if not isinstance(value, dict):
            return cls()
        names = {item.name for item in fields(cls)}
        found = cls(**{name: item for name, item in value.items() if name in names})
        found.gpus = [GpuUse.from_json(gpu) for gpu in found.gpus]
        return found

    @property
    def known(self) -> bool:
        """Whether the account's runs are known: checked, and the latest check succeeded."""
        return self.checked_at is not None and not self.error

    @property
    def gpu_spent(self) -> bool:
        # None: the account has no GPU time limit.
        return self.gpu_seconds is not None and self.gpu_seconds <= 0

    def record(self, found: Inventory, now: float) -> None:
        self.runs, self.gpu_seconds = found.runs, found.gpu_seconds
        self.gpu_refresh_at, self.devices = found.gpu_refresh_at, found.devices
        self.memory_available, self.gpus = found.memory_available, found.gpus
        self.checked_at, self.error = now, None

    def age(self, now: float) -> int | None:
        return None if self.checked_at is None else max(0, round(now - self.checked_at))

    def memory_short(self, account: str, peak: int | None, reserved: int) -> str | None:
        """Why the available memory, less reserved bytes, is below MEMORY_MARGIN times a job's peak
        on the account (D-8); None when it is not, or either is unknown."""
        if self.memory_available is None or not peak:
            return None
        available = self.memory_available - reserved
        if available >= MEMORY_MARGIN * peak:
            return None
        return (
            f"Waiting for memory on {account}: {gib(available)} available, below {MEMORY_MARGIN} times "
            f"the job's estimated peak of {gib(peak)}"
        )

    def gpu_short(self, account: str, peak: int | None, taken: int) -> str | None:
        """Why no free GPU has a job's GPU memory peak free on the account, once taken runs have the
        free GPUs a new run gets first (GpuUse.most_free_first); None when one has, or when a
        remaining free GPU's memory or the peak is unknown (D-8)."""
        if not peak or not self.gpus:
            return None
        left = sorted((gpu for gpu in self.gpus if gpu.free), key=GpuUse.most_free_first)[taken:]
        if any(gpu.memory_free is None or gpu.memory_free >= peak for gpu in left):
            return None
        return f"Waiting for GPU memory on {account}: no free GPU has the job's estimated peak of {gib(peak)}"


class DiscoveryFile:
    """accounts.json in the state directory: the worker's last Discovery of each account."""

    def __init__(self, state_dir: Path):
        self.path = state_dir / DISCOVERY

    def load(self) -> dict[str, Discovery]:
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return (
            {account: Discovery.from_json(value) for account, value in saved.items()}
            if isinstance(saved, dict)
            else {}
        )

    def save(self, found: dict[str, Discovery]) -> None:
        """Writes only a change: the worker saves every cycle, but discoveries are minutes apart."""
        atomic_json(self.path, {account: asdict(item) for account, item in found.items()}, if_changed=True)


class Capacity:
    """Slots on each account: this queue's outstanding runs plus other runs discovered there."""

    def __init__(self, config: Config, discovery: dict[str, Discovery], jobs: list[JobRecord]):
        """jobs are this queue's active jobs; the outstanding ones hold slots. discovery may be the
        Discoverer's own, which its refreshes keep current."""
        self.config = config
        self.discovery = discovery
        self.jobs = jobs

    def track(self, job: JobRecord) -> None:
        """Count a job of this queue as it is now, such as one the worker just launched, instead of as
        it was when jobs were read."""
        self.jobs = [*(other for other in self.jobs if other.id != job.id), job]

    def _found(self, account: str) -> Discovery:
        return self.discovery.get(account) or Discovery()

    def limit(self, account: str, pool: Pool) -> int:
        return getattr(self.config.account(account), pool + "_limit")

    def holders(self, account: str) -> list[JobRecord]:
        """This queue's runs holding the account's slots."""
        return [job for job in self.jobs if job.outstanding and job.attempts[-1].account == account]

    def used(self, account: str) -> dict[Pool, int]:
        """Runs holding the account's CPU and GPU slots, and GPU slots other processes hold (see
        held_by_others). A run of unknown resource holds both."""
        ours = self.holders(account)
        refs = {job.remote_ref.lower() for job in ours}
        counts = {pool: sum(job.pool == pool for job in ours) for pool in POOLS}
        for ref, resource in self._found(account).runs.items():
            if ref.lower() not in refs:
                for pool in POOLS:
                    counts[pool] += resource in {pool, "unknown"}
        counts["gpu"] += self.held_by_others(account)
        return counts

    def held_by_others(self, account: str) -> int:
        """GPU slots that other processes hold on a shared machine (D-8): the account's GPUs they use
        while no run of this runner holds them, less the GPUs it may use beyond its gpu_limit, which
        keep that many slots free. Such a slot frees at a time nothing estimates."""
        spare = len(self.config.account(account).gpu_devices) - self.limit(account, "gpu")
        return max(0, busy_gpus(self._found(account).gpus) - spare)

    def full(self, account: str, pool: Pool, *, reserved: int = 0) -> bool:
        """reserved counts jobs about to take slots there, such as ones preparing."""
        return self.used(account)[pool] + reserved >= self.limit(account, pool)

    def obstacle(self, account: str, pool: Pool, *, reserved: int = 0) -> str | None:
        """Why no new run can start on the account now; None if one can."""
        found = self._found(account)
        if not found.known:
            return f"Run discovery on {account} unavailable; waiting before new launches"
        if self.full(account, pool, reserved=reserved):
            if pool == "gpu" and self.held_by_others(account):
                total = len(self.config.account(account).gpu_devices)
                return f"Waiting for a GPU on {account}: {other_processes(busy_gpus(found.gpus), total)}"
            return waiting_for_capacity(account, pool)
        if pool == "gpu" and found.gpu_spent:
            return f"Waiting for available GPU quota on {account}"
        return None

    def admission(self, job: JobRecord, account: str, estimator: Estimator) -> str | None:
        """Why the account's machine cannot take the job now, for memory or GPU memory; None if it can
        (D-8; Discovery.memory_short and gpu_short). Only where the last discovery read the machine
        and the job has an estimate there: else the slots alone decide, and with no estimate a GPU
        job needs a GPU nobody uses (see used).

        This queue's runs on the account that the provider accepted after the reading, or has not
        accepted yet, are not in it: their estimated peaks come off the memory it found, and they took
        free GPUs with the most free memory, as a new run gets them (own reasoning).
        """
        found = self._found(account)
        if found.memory_available is None and not found.gpus:
            return None
        estimate = estimator.estimate(job, account)
        if estimate is None:
            return None
        since = [
            run
            for run in self.holders(account)
            if run.attempts[-1].accepted_at is None or run.attempts[-1].accepted_at > found.checked_at
        ]
        peaks = (estimator.estimate(run, account) for run in since)
        reserved = sum(other.memory_peak or 0 for other in peaks if other)
        short = found.memory_short(account, estimate.memory_peak, reserved)
        if short is None and job.spec.gpu:
            taken = sum(run.pool == "gpu" for run in since)
            short = found.gpu_short(account, estimate.gpu_memory_peak, taken)
        return short

    def free(self, account: str, pool: Pool) -> int | None:
        """How many new runs could start on the account now; None while its runs are unknown."""
        found = self._found(account)
        if not found.known:
            return None
        if pool == "gpu" and found.gpu_spent:
            return 0
        return max(0, self.limit(account, pool) - self.used(account)[pool])


class Discoverer(Component):
    """Reads each account's inventory at most every discovery_seconds, backing off after failures."""

    def __init__(self, context):
        super().__init__(context)
        self.found: dict[str, Discovery] = defaultdict(Discovery)

    def refresh(self, account: str) -> Discovery:
        found = self.found[account]
        now = time.time()
        due = found.checked_at is None or now - found.checked_at >= self.config.discovery_seconds
        if now < found.retry_at or not due:
            return found
        try:
            self.heartbeat(stage=f"discovering runs on {account}")
            # Quota is read with the runs, not per launch: failover weighs every account each cycle.
            found.record(self.provider(account).inventory(), now)
        except Exception as error:
            found.error = safe_message(error)
            found.retry_at = now + self.config.retry_seconds
        return found

    def forget(self, account: str, ref: str) -> None:
        """A run of this queue ended, so it no longer holds a slot there."""
        self.found[account].runs.pop(ref.lower(), None)

    def save(self) -> None:
        DiscoveryFile(self.config.state_dir).save(self.found)

"""Placement (D-6): where queued jobs that are not pinned to an account start, by Min-min with aging.

Maheswaran et al. 1999 (Maheswaran99) map a set of tasks onto machines at each mapping event. Here a
mapping event is a dispatch cycle, and a machine is a slot of an account's pool: its ready time is
when the slot should be free, and a job's expected time to compute there is its estimate's total
(upload, setup and run; see estimates.Estimate). The paper's machines are dedicated, its estimates
nearly exact and remapping free. Here other people's runs hold slots for unknown times and estimates
err widely (Smith98: 41-65% of mean run time), so a job starts only on a slot that is free now,
waits for a busy one only when it should finish sooner there, and is mapped again next cycle. A job
that has started preparing (uploading) keeps its account.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Hashable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import partial
from typing import NamedTuple

from ..estimates import Estimate, Estimator
from ..models import ENDED, JobRecord, Pool
from .capacity import POOLS, Capacity, Discovery
from .context import Component
from .datasets import DatasetAccess

# Aging against starvation (Maheswaran99, printed p. 119): a job's completion time is divided by
# ζ = 1 + age/σ, its age counted in mapping events, with the paper's σ.
SIGMA = 10


def clock(when: float) -> str | None:
    """A local ISO time to the minute, or None for a time nothing estimates (infinity).

    To the minute, so a reason that names it changes only when the expectation does.
    """
    if not math.isfinite(when):
        return None
    return datetime.fromtimestamp(round(when / 60) * 60).astimezone().isoformat(timespec="minutes")


def accepts(provider, spec) -> bool:
    """Whether the provider can run the spec, by its own check, which makes no remote call."""
    try:
        provider.check(spec)
    except ValueError:
        return False
    return True


class Assignment(NamedTuple):
    """A job's place in a mapping: its slot's key, and when it should start and finish there."""

    slot: Hashable
    start: float
    finish: float


class Slots:
    """When each slot of each (account, pool) should be free: Min-min's machine ready times.

    Free slots are ready now; a busy one when its run should end, or never (infinity) when nothing
    says when. Each key's times are kept as a heap, so the earliest is first.
    """

    def __init__(self, ready: dict[Hashable, list[float]]):
        self.ready = {key: sorted(times) for key, times in ready.items()}

    def earliest(self, key) -> float:
        times = self.ready.get(key)
        return times[0] if times else math.inf

    def take(self, key, seconds: float) -> tuple[float, float]:
        """Give key's earliest slot to a job that takes seconds there: (its start, its finish)."""
        start = self.earliest(key)
        if self.ready.get(key):
            heapq.heapreplace(self.ready[key], start + seconds)
        return start, start + seconds

    @classmethod
    def build(cls, capacity: Capacity, estimator: Estimator, preparing: list[JobRecord], now: float) -> Slots:
        """Every configured account's slots; then jobs preparing there take the next ones for their
        estimated total (forever without an estimate), as they will once their uploads finish."""
        slots = cls(
            {
                (account.id, pool): _ready(capacity, estimator, account.id, pool, now)
                for account in capacity.config.accounts
                for pool in POOLS
            }
        )
        for job in preparing:
            found = estimator.estimate(job, job.account)
            slots.take((job.account, job.pool), found.total if found else math.inf)
        return slots


def _ready(capacity: Capacity, estimator: Estimator, account: str, pool: Pool, now: float) -> list[float]:
    """The ready times of an account's slots in one pool.

    This queue's runs end when the estimator says, never without an estimate; runs found there that
    are not this queue's at an unknown time, so never. A slot frees once fewer runs than the limit
    hold the pool, so with more runs than slots (a lowered limit) the slots are the latest ends.
    """
    limit, free = capacity.limit(account, pool), capacity.free(account, pool)
    if free is None or (free == 0 and not capacity.full(account, pool)):
        return [math.inf] * limit  # Its runs are unknown, or its GPU time is spent.
    ours = [job for job in capacity.holders(account) if job.pool == pool]
    ends = [now + left if (left := estimator.remaining(job, now)) is not None else math.inf for job in ours]
    ends += [math.inf] * (capacity.used(account)[pool] - len(ours))
    return heapq.nlargest(limit, ends + [now] * limit)


def min_min(
    etc: dict[str, dict[Hashable, float]], slots: Slots, age: dict[str, float], now: float
) -> dict[str, Assignment]:
    """Map every job onto a slot by Min-min with aging (Maheswaran99, printed pp. 116 and 119).

    etc[job][key] is the job's expected time to compute on a slot of key, one entry per candidate
    (at least one); age[job] counts the mapping events it has waited. Each round, every unmapped
    job's earliest completion is found over its candidates; the job whose earliest completion,
    divided by ζ = 1 + age/σ, is smallest gets that slot, which is then busy until that completion.
    Ties go to the job, and then the candidate, listed first.

    Aging divides the time from this mapping event (now) to the completion. The paper divides the
    wall-clock completion time c_ij = b_i + e_ij (printed pp. 110-111) and does not say where its
    clock starts; divided on the real clock, one event of age would outweigh any difference in run
    time (own reasoning).
    """

    def completion(job, key):
        return slots.earliest(key) + etc[job][key]

    mapped = {}
    while len(mapped) < len(etc):
        # Each unmapped job's candidate with the earliest completion (p. 116).
        fastest = {job: min(etc[job], key=partial(completion, job)) for job in etc if job not in mapped}
        # The job whose earliest completion, divided by ζ (p. 119), is smallest...
        chosen = min(fastest, key=lambda job: (completion(job, fastest[job]) - now) / (1 + age[job] / SIGMA))
        # ...takes that slot, which is busy until the job completes there.
        key = fastest[chosen]
        mapped[chosen] = Assignment(key, *slots.take(key, etc[chosen][key]))
    return mapped


class Copies(Enum):
    """What a job needs to go to an account (Placement.copies): no dataset copies, since it can read
    every dataset there; copies of some, which only aliased inputs can have; or it cannot go there."""

    NOT_NEEDED = "not needed"
    NEEDED = "needed"
    CANNOT_GO = "cannot go"


@dataclass(frozen=True)
class Placed:
    """Where placement put a job: the account, when its slot should be free and the job finish, and
    how many earlier runs the estimate rests on."""

    account: str
    start: float
    finish: float
    runs: int

    def waiting(self, pool: Pool) -> str:
        when = clock(self.start)
        free = f"expected free at {when}" if when else "no estimate says when one frees"
        return f"Waiting for a {pool.upper()} slot on {self.account}, where it should finish soonest; {free}"

    def moved(self, origin: str) -> str:
        return (
            f"Moved from {origin}: expected to finish at {clock(self.finish)} on {self.account}, "
            f"estimated from {self.runs} earlier runs"
        )


class Placement(Component):
    """Maps queued jobs that are not pinned onto the slots where they should finish soonest (D-6)."""

    def __init__(self, context, *, datasets: DatasetAccess):
        super().__init__(context)
        self.datasets = datasets

    def map(
        self, pending: list[JobRecord], capacity: Capacity, estimator: Estimator, now: float
    ) -> dict[str, Placed]:
        """Where each pending job that placement may move should start, by job ID.

        Jobs without an estimate on any account they may go to are left out, for the usual path.
        capacity carries each account's latest discovery; estimator is the dispatch cycle's. A job's
        age is the dispatch cycles it has waited, counted from its creation, so it need not be written
        every cycle.
        """
        memory = self.history.machine_memory()
        options = {
            job.id: self._options(job, capacity, estimator, memory)
            for job in pending
            if self._movable(job, now)
        }
        jobs = [job for job in pending if options.get(job.id)]
        etc = {
            job.id: {(account, job.pool): found.total for account, found in options[job.id].items()}
            for job in jobs
        }
        age = {job.id: (now - job.created_at) / self.config.poll_seconds for job in jobs}
        slots = Slots.build(capacity, estimator, [job for job in pending if job.state == "preparing"], now)
        return {
            job_id: Placed(slot[0], start, finish, options[job_id][slot[0]].runs)
            for job_id, (slot, start, finish) in min_min(etc, slots, age, now).items()
        }

    def _movable(self, job: JobRecord, now: float) -> bool:
        """Whether placement may move the job: queued, not pinned, on a configured account, and not
        backing off after a rejected launch."""
        return (
            job.state == "queued"
            and not job.pinned
            and job.account in {account.id for account in self.config.accounts}
            and job.next_action_at <= now
        )

    def _options(self, job: JobRecord, capacity: Capacity, estimator: Estimator, memory: dict) -> dict:
        """The job's estimate on each account it may go to: one whose runs are known, whose GPU time
        and memory fit the estimate where they are known, whose machine admits the job now (D-8:
        D-6 keeps a job off a shared machine short of free memory), and that it can reach, with
        dataset copies only where they are allowed."""
        allowed = self.config.transfer or job.transfer
        found = {}
        for account in self.config.accounts:
            discovery = capacity.discovery.get(account.id)
            if not (discovery and discovery.known) or not (estimate := estimator.estimate(job, account.id)):
                continue
            fits = self._fits(job, estimate, discovery, memory.get(account.id))
            if fits and not capacity.admission(job, account.id, estimator):
                copies = self.copies(job, account.id)
                if copies is Copies.NOT_NEEDED or (copies is Copies.NEEDED and allowed):
                    found[account.id] = estimate
        return found

    @staticmethod
    def _fits(job: JobRecord, estimate: Estimate, discovery: Discovery, memory: int | None) -> bool:
        """GPU time left for the run's upper estimate, and machine memory for its peak, where known."""
        quota = discovery.gpu_seconds if job.spec.gpu else None
        peak = estimate.memory_peak
        enough_memory = memory is None or peak is None or memory >= peak
        return (quota is None or quota >= estimate.high) and enough_memory

    def copies(self, job: JobRecord, account: str) -> Copies:
        """Whether the job would need dataset copies on the account, or cannot go there at all.

        It cannot go to an account that its provider's check refuses, that rejected one of its
        launches or lost one of its runs (so it cannot bounce between full or failing accounts), or
        that cannot read datasets other than aliased inputs, which alone can be copied; nor while
        that is unknown. Failover and placement both ask this.
        """
        if any(attempt.account == account and attempt.state in ENDED for attempt in job.attempts):
            return Copies.CANNOT_GO
        if not accepts(self.provider(account), job.spec):
            return Copies.CANNOT_GO
        missing = self.datasets.unreadable(job, account)
        if missing is None or not all(key.startswith("input:") for key in missing):
            return Copies.CANNOT_GO
        return Copies.NEEDED if missing else Copies.NOT_NEEDED

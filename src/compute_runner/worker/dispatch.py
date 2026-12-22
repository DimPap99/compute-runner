"""Placing pending jobs: in order within each account's pool, moving them when failover allows.

With placement "estimate", jobs that are not pinned to an account go where placement maps them
(see placement.py); every other job takes the path above.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from ..estimates import Estimator
from ..models import ACTIVE, PENDING, JobRecord, Pool
from .capacity import Capacity, Discoverer, queued_behind_admission, waiting_for_capacity
from .context import Component
from .datasets import DatasetAccess
from .placement import Copies, Placed, Placement
from .preparation import Preparer
from .submission import Submitter


def queued_behind(account: str) -> str:
    return f"Queued behind a job preparing on {account}"


@dataclass(frozen=True)
class Wait:
    """Why jobs wait on one account's pool, and whether the account itself cannot start work now.

    Only an account that cannot start work lets its jobs fail over to another.
    """

    reason: str
    account_unavailable: bool


@dataclass
class Cycle:
    """What one dispatch pass learned: why each (account, pool) waits, and which accounts could start work.

    Its one Estimator, which reads the history once, serves placement and admission alike. So does
    its one Capacity, which reads this queue's active jobs once and counts each run the pass
    launches as it launches it (Capacity.track); its discoveries are the Discoverer's own, which
    refreshes keep current.
    """

    estimator: Estimator
    capacity: Capacity
    waiting: dict[tuple[str, Pool], Wait] = field(default_factory=dict)
    targets: dict[tuple[str, Pool], bool] = field(default_factory=dict)


class Dispatcher(Component):
    def __init__(
        self,
        context,
        *,
        discoverer: Discoverer,
        datasets: DatasetAccess,
        preparer: Preparer,
        submitter: Submitter,
        stop: threading.Event,
    ):
        super().__init__(context)
        self.discoverer = discoverer
        self.preparer = preparer
        self.submitter = submitter
        self.stop = stop
        # Which accounts a job can reach, for failover too, and where it should start (D-6).
        self.placement = Placement(context, datasets=datasets)

    def dispatch(self, pending: list[JobRecord]) -> None:
        cycle = Cycle(
            Estimator(self.history, self.config),
            Capacity(self.config, self.discoverer.found, self.store.list(ACTIVE)),
        )
        now = time.time()
        placed = self._map(pending, cycle, now) if self.config.placement == "estimate" else {}
        configured = {account.id for account in self.config.accounts}
        for original in pending:
            if self.stop.is_set():
                break
            job = self.store.get(original.id)
            if job.state not in PENDING:
                continue
            if job.account not in configured:
                # Usually an account added after this worker started; it runs once the worker restarts.
                self._hold(
                    job, f"Account {job.account} is unknown to the running worker; restart it or move the job"
                )
                continue
            if job.id in placed and job.state == "queued" and not job.pinned:
                self._start_placed(job, placed[job.id], cycle, now)
            else:
                self._place(job, cycle)

    def _map(self, pending: list[JobRecord], cycle: Cycle, now: float) -> dict[str, Placed]:
        """Placement's choice for the jobs it may move, over every account's latest discovery."""
        for account in self.config.accounts:
            self.discoverer.refresh(account.id)
        return self.placement.map(pending, cycle.capacity, cycle.estimator, now)

    def _start_placed(self, job: JobRecord, placed: Placed, cycle: Cycle, now: float) -> None:
        """Start a job on the slot placement chose when that slot is free now, moving the job there if
        needed; otherwise it waits, and is mapped again next cycle.

        The account must also admit it now, counting jobs preparing there, any capacity rejection this
        cycle and the jobs started since the mapping (see _admission): the provider is authoritative,
        and an estimate can see a busy slot as free.
        """
        key = (placed.account, job.pool)
        wait = cycle.waiting.get(key)
        if placed.start > now:
            reason = placed.waiting(job.pool)
        elif wait and wait.account_unavailable:
            reason = wait.reason
        else:
            reason = self.obstacle(*key, cycle, reserve=True) or self._admission(job, key, cycle)
        if reason:
            self._hold(job, reason)
            return
        if placed.account != job.account:
            job = self.store.place(job.id, placed.account, placed.moved(job.account))
            if job is None:  # It changed meanwhile, such as by a cancellation.
                return
        self._start(job, cycle)

    def _place(self, job: JobRecord, cycle: Cycle) -> None:
        key = (job.account, job.pool)
        backing_off = job.next_action_at > time.time()
        if backing_off and job.state == "preparing":
            # Its uploads wait for a retry or for provider processing; later jobs keep their place.
            cycle.waiting.setdefault(key, Wait(queued_behind(job.account), False))
            return
        wait = self._wait(job, key, cycle, backing_off)
        if wait:
            job = self._fail_over(job, wait, cycle)
            if job is None:
                return
        self._start(job, cycle)

    def _wait(self, job: JobRecord, key, cycle: Cycle, backing_off: bool) -> Wait | None:
        """Why the job cannot start on its account now; None if it can."""
        if backing_off:
            # Queued jobs back off only after the provider rejected a launch for capacity or quota.
            cycle.waiting.setdefault(key, Wait(waiting_for_capacity(*key), True))
            return Wait(job.wait_reason or cycle.waiting[key].reason, True)
        if key not in cycle.waiting and (reason := self.obstacle(*key, cycle)):
            cycle.waiting[key] = Wait(reason, True)
        if key in cycle.waiting:
            return cycle.waiting[key]
        reason = self._admission(job, key, cycle)
        return Wait(reason, True) if reason else None

    def _admission(self, job: JobRecord, key: tuple[str, Pool], cycle: Cycle) -> str | None:
        """Why the account of key cannot take the job now (Capacity.admission); None if it can.

        A job it refuses holds the later jobs of the same account and pool this cycle, so the queue
        keeps its order and a large job is not starved by smaller ones behind it that fit (own
        reasoning). They may fail over, but only to an account that admits them (see _alternative).
        """
        reason = cycle.capacity.admission(job, key[0], cycle.estimator)
        if reason:
            cycle.waiting[key] = Wait(queued_behind_admission(key[0]), True)
        return reason

    def _fail_over(self, job: JobRecord, wait: Wait, cycle: Cycle) -> JobRecord | None:
        """The job moved to an account that can start it, or None once it is left waiting."""
        target, copy = None, False
        if wait.account_unavailable and self.config.failover != "off":
            target, copy = self._alternative(job, cycle)
        allowed = target and (not copy or self.config.transfer or job.transfer)
        # Only queued jobs move by themselves; one that is preparing keeps its uploads.
        if not (allowed and self.config.failover == "auto" and job.state == "queued"):
            self._hold(job, wait.reason, target, copy)
            return None
        return self.store.place(job.id, target, f"Moved from {job.account}: {wait.reason}")

    def _start(self, job: JobRecord, cycle: Cycle) -> None:
        key = (job.account, job.pool)
        # The job takes a slot on its account, so that account's cached availability is stale.
        cycle.targets.pop(key, None)
        if not self.preparer.prepare(job):
            if self.store.get(job.id).state == "preparing":
                cycle.waiting.setdefault(key, Wait(queued_behind(job.account), False))
            return
        job = self.store.get(job.id)
        if job.state != "preparing":
            return
        # Recheck occupancy and admission after uploads; external changes can still race; the provider is
        # authoritative. A job refused here waits, preparing, until its account takes it.
        refreshed = self.discoverer.refresh(job.account)
        if refreshed.error or cycle.capacity.full(*key) or self._admission(job, key, cycle):
            return
        launched = self.submitter.submit(job)
        # Its run holds a slot from now, and counts in admission as a run since the reading (D-8).
        cycle.capacity.track(self.store.get(job.id))
        if not launched:
            cycle.waiting.setdefault(key, Wait(waiting_for_capacity(*key), True))

    def obstacle(self, account: str, pool: Pool, cycle: Cycle, *, reserve: bool = False) -> str | None:
        """Why no new run can start on the account now; None if one can.

        reserve counts jobs already preparing there, which take the next slots.
        """
        self.discoverer.refresh(account)
        preparing = self.store.list({"preparing"}) if reserve else []
        reserved = sum(job.account == account and job.pool == pool for job in preparing)
        return cycle.capacity.obstacle(account, pool, reserved=reserved)

    def _alternative(self, job: JobRecord, cycle: Cycle) -> tuple[str | None, bool]:
        """The first other account, in preference order, that can start the job now: (account, copy).

        copy is true when that account cannot read some of the job's datasets, so they would be
        copied there; an account that reads them all wins over an earlier one that needs copies.
        Only aliased inputs can be copied. (None, False) when no account fits.

        cycle.targets caches each account's availability for this cycle. Work already preparing
        there counts, so a burst moves no more jobs than an account can start. The account's machine
        must also admit the job (Capacity.admission), so a job never moves to one that lacks the
        memory it waits for. Which accounts the job can reach at all is Placement.copies's rule.
        """
        fallback = None
        for account in self.config.accounts:
            if account.id == job.account or not self._available(account.id, job.pool, cycle):
                continue
            if cycle.capacity.admission(job, account.id, cycle.estimator):
                continue
            copies = self.placement.copies(job, account.id)
            if copies is Copies.NOT_NEEDED:
                return account.id, False
            if copies is Copies.NEEDED and fallback is None:
                fallback = account.id
        return fallback, fallback is not None

    def _available(self, account: str, pool: Pool, cycle: Cycle) -> bool:
        """Whether the account could start a run of the pool now."""
        key = (account, pool)
        if key not in cycle.targets:
            cycle.targets[key] = self.obstacle(account, pool, cycle, reserve=True) is None
        return cycle.targets[key]

    def _hold(self, job: JobRecord, reason: str, suggested: str | None = None, copy: bool = False) -> None:
        """Keep a pending job waiting, with a visible reason and an account that could start it now."""
        if job.wait_reason != reason or job.suggested_account != suggested or job.suggested_transfer != copy:
            self.store.update(
                job.id,
                expected=PENDING,
                wait_reason=reason,
                suggested_account=suggested,
                suggested_transfer=copy,
            )

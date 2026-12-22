"""Following a submitted run: its remote state becomes the job's, or the job waits to reconcile.

A run lost before its workload started launches again (D-10): nothing of it ran, so repeating it
cannot repeat its work.
"""

from __future__ import annotations

import time

from ..models import TERMINAL, Attempt, JobRecord
from ..providers import safe_message
from .capacity import Discoverer
from .context import Component

# Job states for the providers' run states.
REMOTE_STATES = {
    "queued": "remote_queued",
    "running": "running",
    "cancelling": "running",
    "succeeded": "succeeded",
    "failed": "failed",
    "cancelled": "cancelled",
}
# Why a run ended, by job state, when the provider does not say (Kaggle); a failed run's usage
# record refines it once downloaded (see results.JobOutputs).
CAUSES = {"failed": "workload", "cancelled": "cancelled"}
# How often a job launches again after runs lost before their workload started.
RELAUNCHES = 2


class Poller(Component):
    def __init__(self, context, discoverer: Discoverer):
        super().__init__(context)
        self.discoverer = discoverer

    def poll(self, job: JobRecord) -> None:
        attempt = job.attempts[-1]
        now = time.time()
        try:
            status = self.provider(attempt.account).status(attempt.ref)
        # Any failure, such as an account no longer configured (ValueError): an error raised from
        # here would end every cycle at this job, so no other job would be polled or placed.
        except Exception as error:
            self._unreachable(job, attempt, error, now)
            return
        state = REMOTE_STATES.get(status["state"])
        if state is None:
            self._unconfirmed(job, attempt, status, now)
        else:
            self._observed(job, attempt, status, state, now)

    def _expired(self, attempt: Attempt, now: float) -> bool:
        return now - attempt.started_at >= self.config.reconcile_seconds

    def _unreachable(self, job: JobRecord, attempt: Attempt, error: Exception, now: float) -> None:
        """The provider did not answer: keep the slot reserved, and ask for attention once it is too long."""
        uncertain = attempt.state in {"submitting", "uncertain"}
        missing = getattr(error, "kind", None) == "missing"
        if uncertain:
            attempt.state = "uncertain"
        # expected: an operator may have resolved or cancelled the job during the remote call.
        self.store.update(
            job.id,
            expected={job.state},
            state="needs_attention" if self._expired(attempt, now) and (uncertain or missing) else job.state,
            attempts=job.attempts,
            error=safe_message(error),
            wait_reason="Reconciling submission; no duplicate will launch"
            if uncertain
            else "Remote status unavailable; capacity remains reserved",
            next_action_at=now + self.config.poll_seconds,
        )

    def _unconfirmed(self, job: JobRecord, attempt: Attempt, status: dict, now: float) -> None:
        """The provider answered with a state it does not map to one of ours."""
        self.store.update(
            job.id,
            expected={job.state},
            remote_state=status.get("detail"),
            state="needs_attention" if self._expired(attempt, now) else job.state,
            wait_reason="Remote execution not confirmed; capacity remains reserved",
            next_action_at=now + self.config.poll_seconds,
        )

    def _observed(self, job: JobRecord, attempt: Attempt, status: dict, state: str, now: float) -> None:
        # Times are set as the worker sees each change, so runs it saw before keeping them stay
        # unknown; a submission whose outcome was uncertain is accepted when the provider shows it.
        if attempt.state != "accepted":
            attempt.state, attempt.accepted_at = "accepted", now
        if state == "running" and job.state != "running" and attempt.running_at is None:
            attempt.running_at = now
        changes = dict(
            state=state,
            remote_state=status.get("detail"),
            attempts=job.attempts,
            error=safe_message(status["error"]) if status.get("error") else None,
            wait_reason=f"Cancellation requested on {attempt.account}"
            if status["state"] == "cancelling"
            else None,
            next_action_at=now + self.config.poll_seconds,
        )
        if state in TERMINAL:
            attempt.finished_at, attempt.cause = now, status.get("cause") or CAUSES.get(state)
            self.discoverer.forget(attempt.account, attempt.ref)
            if self._lost_before_start(job, status):
                self._relaunch(job, attempt, status)
                return
            changes["finished_at"] = now
        self.store.update(job.id, expected={job.state}, **changes)

    @staticmethod
    def _lost_before_start(job: JobRecord, status: dict) -> bool:
        """The run ended without a result, its phase markers show its workload never started, and
        the job has not launched again RELAUNCHES times yet. Unknown evidence counts as started."""
        return (
            status.get("cause") == "lost"
            and status.get("workload_started") is False
            and sum(earlier.state == "lost" for earlier in job.attempts) < RELAUNCHES
        )

    def _relaunch(self, job: JobRecord, attempt: Attempt, status: dict) -> None:
        """Queue the job again, as after a passing rejection, so the dispatcher launches the next
        attempt, here or, through failover, elsewhere. The machine may have lost its files with the
        run, so the job's uploads are checked again."""
        attempt.state = "lost"
        attempt.error = safe_message(status["error"]) if status.get("error") else None
        lost = sum(earlier.state == "lost" for earlier in job.attempts)
        self.store.update(
            job.id,
            expected={job.state},
            state="queued",
            attempts=job.attempts,
            remote_state=None,
            error=None,
            upload_refs={},
            wait_reason=f"Run lost on {attempt.account} before its workload started; "
            f"launching again ({lost} of {RELAUNCHES})",
            next_action_at=0,
        )

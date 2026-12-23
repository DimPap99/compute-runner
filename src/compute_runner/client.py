"""Public API. Submitting is local; a worker owns remote scheduling."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

from .agent import AgentClient
from .bundle import describe, snapshot
from .history import UsageHistory
from .models import MOVABLE, SSH_PATH, BatchRecord, Config, JobRecord, JobSpec, input_reference
from .providers import Provider, connect, safe_message
from .reruns import Reruns
from .results import derived_source, experiment_dir
from .runtime import json_digest, safe_relative
from .store import Store
from .worker import Worker, WorkerFiles, collect_outputs

# A wait fails once no worker has run for this long.
WORKER_GONE_SECONDS = 30
# How often a wait reads the queue, at most.
WAIT_STEP_SECONDS = 2


class Client:
    def __init__(self, *, config: Config | None = None, state_dir=None, providers=None):
        """providers optionally supplies ready Provider instances by account ID."""
        self.config = (config or Config.read()).model_copy(deep=True)
        if state_dir is not None:
            self.config.state_dir = Path(state_dir).expanduser().resolve()
        self.store = Store(self.config.state_dir)
        self.history = UsageHistory(self.store)
        self.reruns = Reruns(self)
        self._providers: dict[str, Provider] = dict(providers or {})

    def provider(self, account: str | None = None) -> Provider:
        """The adapter for a configured account, or the default one; connecting does not authenticate."""
        account = self.config.account(account)
        if account.id not in self._providers:
            # Concurrent first uses (worker and download threads) share one instance.
            self._providers.setdefault(account.id, connect(account, self.config))
        return self._providers[account.id]

    def preview(self, spec: JobSpec, account: str | None = None):
        """The files a submission would upload and its experiment folder; no remote calls."""
        spec = self._normalize(spec, self.config.account(account))
        self.provider(account).check(spec)
        experiment = experiment_dir(spec, self.config)
        return describe(self._local(spec), skip=[experiment.parent]) | {"experiment_dir": str(experiment)}

    def draft(self, spec: JobSpec, plan: dict, account: str | None = None) -> JobRecord:
        """The job that submitting spec on account would queue, unsaved, to estimate it (D-7).

        plan is the spec's preview. Nothing is snapshotted, so its bundles have sizes but no digests.
        """

        def bundle(part):
            return dict(digest=None, bytes=part["bytes"])

        saved = dict(
            single_file=plan["single_file"],
            source=bundle(plan),
            inputs={alias: bundle(part) for alias, part in plan["inputs"].items()},
        )
        return JobRecord.new(spec, saved, self.config.account(account).id, Path(plan["experiment_dir"]))

    def _normalize(self, spec, account=None):
        """Absolute paths, job:ID inputs naming complete job IDs, and ssh inputs naming their machine.

        An ssh:/PATH input means the account's own machine, so it keeps meaning that machine
        if the job moves: elsewhere it can only be copied.
        """
        spec = JobSpec.model_validate(spec.model_dump())
        spec.source = spec.source.expanduser().absolute()
        if spec.results_dir is not None:
            spec.results_dir = spec.results_dir.expanduser().absolute()
        inputs = {}
        for alias, value in spec.inputs.items():
            reference = input_reference(value)
            if reference is None:
                inputs[alias] = value.expanduser().absolute()
            elif reference[0] == "job":
                job_id, _, path = reference[1].partition("/")
                job_id = self.store.resolve_id(job_id)
                inputs[alias] = Path(f"job:{job_id}/{safe_relative(path)}" if path else f"job:{job_id}")
            elif reference[0] == "ssh" and SSH_PATH.match(reference[1])["machine"] is None:
                if account is None or account.provider != "ssh":
                    raise ValueError(f"Name the machine of input {alias}: ssh:NAME:{reference[1]}")
                inputs[alias] = Path(f"ssh:{account.user}:{reference[1]}")
            else:
                inputs[alias] = value
        spec.inputs = inputs
        return spec

    def _local(self, spec):
        """spec for bundling: job outputs as local paths; provider datasets are attached remotely."""
        inputs = {}
        for alias, value in spec.inputs.items():
            reference = input_reference(value)
            if reference is None:
                inputs[alias] = value
            elif reference[0] == "job":
                inputs[alias] = derived_source(reference[1], self.get)
        return spec.model_copy(update={"inputs": inputs})

    @staticmethod
    def _intent(spec):
        # Fields added later are left out at their defaults, so earlier request keys still replay.
        added = {"params": {}, "results_dir": None, "memory_limit": None, "core_limit": None}
        unset = {key for key, empty in added.items() if getattr(spec, key) == empty}
        return spec.model_dump(mode="json", exclude=unset)

    def submit(
        self, spec: JobSpec, *, request_key: str | None = None, account: str | None = None
    ) -> JobRecord:
        return self.submit_batch([spec], request_key=request_key, account=account).jobs[0]

    @staticmethod
    def check_batch_size(specs):
        if not 1 <= len(specs) <= 1000:
            raise ValueError("A batch must contain between 1 and 1000 jobs")

    @staticmethod
    def _fingerprint(value, request_key, account=None):
        if request_key is not None and (
            not isinstance(request_key, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", request_key)
        ):
            raise ValueError(
                "Request key must be 1–128 letters, digits, dots, underscores, colons, slashes or hyphens"
            )
        # An explicit account is part of the intent; requests without one keep their original fingerprint.
        return json_digest(value if account is None else value | {"account": account})

    def submit_batch(
        self, specs: list[JobSpec], *, request_key: str | None = None, account: str | None = None
    ) -> BatchRecord:
        """Atomically queue a batch; a repeated key returns its original immutable snapshots.

        Keys identify intent, not current file contents. New code needs a new key.
        A conflicting specification is rejected, even after the original batch finishes.
        Jobs are placed on account, which pins them there (D-6), or on the first configured account.
        """
        target = self.config.account(account).id
        self.check_batch_size(specs)
        normalized = [self._normalize(spec, self.config.account(target)) for spec in specs]
        intent = {"submit": [self._intent(spec) for spec in normalized]}
        pinned = account is not None
        return self._queue(
            intent, request_key, account and target, lambda: self._snapshots(normalized, target, pinned)
        )

    def _snapshots(self, specs, target, pinned) -> list[JobRecord]:
        """New jobs of specs on target, each with its files snapshotted; every spec is checked first."""
        for spec in specs:
            self.provider(target).check(spec)
        jobs = []
        for spec in specs:
            experiment = experiment_dir(spec, self.config)
            saved = snapshot(self._local(spec), self.config.state_dir, skip=[experiment.parent])
            jobs.append(JobRecord.new(spec, saved, target, experiment, pinned=pinned))
        return jobs

    def _queue(self, intent: dict, request_key, account, make_jobs) -> BatchRecord:
        """The batch request_key already holds for intent, else one of make_jobs()'s jobs, which get
        their run folders as it commits. account, when the request named one, is part of its intent.

        make_jobs snapshots, so no job is exposed to the worker before every snapshot is made.
        """
        fingerprint = self._fingerprint(intent, request_key, account)
        previous = self.store.request(request_key, fingerprint)
        if previous is not None:
            return previous
        jobs = make_jobs()
        batch = BatchRecord(id=uuid.uuid4().hex, created_at=time.time(), jobs=jobs)
        experiments = {job.id: job.result_dir for job in jobs}
        return self.store.add_batch(
            batch, request_key=request_key, fingerprint=fingerprint, experiments=experiments
        )

    def submit_many(
        self, specs: list[JobSpec], *, request_key: str | None = None, account: str | None = None
    ) -> list[JobRecord]:
        """Queue atomically and return jobs in input order."""
        return self.submit_batch(specs, request_key=request_key, account=account).jobs

    def batch(self, batch_id: str) -> BatchRecord:
        return self.store.batch(batch_id)

    def agent(self) -> AgentClient:
        """Bounded, JSON-serializable API for agents; no authentication on creation."""
        return AgentClient(self)

    def get(self, job_id):
        return self.store.get(job_id)

    def list(self, *, states=None):
        return self.store.list(states)

    def cancel(self, job_id):
        """Cancel pending work locally, or ask the provider to stop an accepted run.

        The worker records a remote cancellation when it next polls the run.
        """
        job = self.get(job_id)
        if job.terminal:
            raise ValueError(f"The job has already finished ({job.state})")
        if job.outstanding:
            attempt = job.attempts[-1]
            if attempt.state != "accepted":
                raise ValueError(f"The submission is unconfirmed; inspect it first: {job.url}")
            if self.provider(attempt.account).cancel(attempt.ref, job.id):
                # Removed before it started: no run remains for the worker to poll.
                attempt.cause, attempt.finished_at = "cancelled", time.time()
                return self.store.update(
                    job_id,
                    state="cancelled",
                    attempts=job.attempts,
                    finished_at=attempt.finished_at,
                    wait_reason=f"Cancelled before it started on {attempt.account}",
                    download_state="disabled",
                )
            return self.store.update(
                job_id, wait_reason=f"Cancellation requested on {attempt.account}", next_action_at=0
            )
        updated = self.store.update(
            job_id,
            expected=MOVABLE,
            state="cancelled",
            finished_at=time.time(),
            wait_reason="Cancelled locally",
            suggested_account=None,
            suggested_transfer=False,
            download_state="disabled",
        )
        if updated is None:
            raise ValueError("Job changed state during cancellation; inspect its current status")
        return updated

    def cancel_many(self, job_ids) -> dict:
        """Cancel each job; one that cannot be cancelled is reported without stopping the others.

        {"cancelled": [job IDs], "failed": {job ID: message}}; jobs already cancelled are left alone.
        """
        cancelled, failed = [], {}
        for job_id in job_ids:
            try:
                if self.get(job_id).state != "cancelled":
                    self.cancel(job_id)
                    cancelled.append(job_id)
            except (ValueError, RuntimeError, OSError) as error:
                failed[job_id] = safe_message(error)
        return dict(cancelled=cancelled, failed=failed)

    def cleanup(
        self,
        *,
        older_than_days: float = 7,
        include_snapshots: bool = False,
        accounts: list[str] | None = None,
        local: bool = True,
        delete: bool = False,
        limit: int | None = None,
    ) -> dict:
        """What this runner left behind, what may go and why (see cleanup.Cleanup); delete removes it.

        accounts limits the remote search to those accounts ([] for none); local includes the
        state directory. The report lists at most limit reclaimable items, and totals for all.
        """
        from .cleanup import Cleanup

        cleanup = Cleanup(
            self,
            older_than_days=older_than_days,
            include_snapshots=include_snapshots,
            accounts=accounts,
            local=local,
        )
        items = cleanup.items()
        report = cleanup.report(items, limit=limit)
        if delete:
            report["deleted"] = cleanup.delete(items)
        return report

    def retry(self, job_id, *, request_key: str | None = None, account: str | None = None) -> JobRecord:
        """Rerun a job's saved snapshot, on its account unless another is given (see Reruns)."""
        return self.reruns.retry_jobs([job_id], request_key=request_key, account=account).jobs[0]

    def retry_jobs(
        self, job_ids, *, request_key: str | None = None, account: str | None = None
    ) -> BatchRecord:
        """Rerun several jobs' saved snapshots as one batch, or none (see Reruns.retry_jobs)."""
        return self.reruns.retry_jobs(job_ids, request_key=request_key, account=account)

    def continue_run(
        self, job_id, *, request_key: str | None = None, account: str | None = None
    ) -> JobRecord:
        """Resume a stopped resumable run from its last verified checkpoint (see Reruns.continue_job)."""
        return self.reruns.continue_job(job_id, request_key=request_key, account=account).jobs[0]

    def move(self, job_id, account: str, *, transfer: bool = False) -> JobRecord:
        """Place a job that has not been submitted on another configured account, and pin it there.

        transfer allows copying datasets that account cannot read from one that can; it also
        applies to a job left on its account.
        """
        job = self.get(job_id)
        target = self.config.account(account).id
        if target == job.account and not (transfer and not job.transfer):
            raise ValueError(f"The job is already on {target}")
        if not job.movable:
            raise ValueError(f"Only jobs that have not been submitted can move; this one is {job.state}")
        self.provider(target).check(job.spec)
        reason = f"Moved from {job.account} on request" if target != job.account else "Dataset copies allowed"
        # Pinned in the same write, so a worker never sees it on its new account unpinned.
        moved = self.store.place(job_id, target, reason, transfer=transfer or job.transfer, pinned=True)
        if moved is None:
            raise ValueError("Job changed state while moving; inspect its current status")
        return moved

    def resolve_not_submitted(self, job_id):
        """Operator assertion after independently confirming no remote execution exists.

        Covers an uncertain submission, and an accepted run the provider no longer knows, such as
        a deleted notebook. Does not submit a replacement. Use retry() after this explicit resolution.
        """
        job = self.get(job_id)
        if job.state != "needs_attention" or not job.attempts:
            raise ValueError("Only a job that needs attention can be marked not submitted")
        job.attempts[-1].state = "rejected"
        job.attempts[-1].error = "Operator confirmed that no remote execution exists"
        return self.store.update(
            job_id,
            expected={"needs_attention"},
            state="blocked",
            attempts=job.attempts,
            error=None,
            wait_reason="Operator resolved missing submission; retry explicitly",
        )

    def wait(self, job_id, *, timeout=None, downloads=True):
        """Return once the job settles; a failed download is returned too (the worker retries it)."""
        jobs, done = self.wait_many([job_id], timeout=timeout, downloads=downloads)
        if not done:
            raise TimeoutError(f"Waiting for {job_id} timed out; the job remains tracked")
        return jobs[0]

    def wait_many(self, job_ids=None, *, batch_id=None, timeout=None, downloads=True):
        """Wait until every selected job settles or timeout passes; return (jobs, all_settled).

        Tolerates a worker restart, but fails once no worker has run for WORKER_GONE_SECONDS.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        watch = self._worker_watch()
        while True:
            _, jobs = self.store.page(batch_id=batch_id, job_ids=job_ids, limit=-1)
            now = time.monotonic()
            if all(job.settled(downloads=downloads) for job in jobs):
                return jobs, True
            if deadline is not None and now >= deadline:
                return jobs, False
            watch()
            step = min(WAIT_STEP_SECONDS, self.config.poll_seconds)
            time.sleep(min(step, deadline - now) if deadline else step)

    def _worker_watch(self):
        """A check to call while waiting on the worker: it raises once no worker has run for
        WORKER_GONE_SECONDS."""
        stopped_since = None

        def check():
            nonlocal stopped_since
            now = time.monotonic()
            if self.worker_health()["running"]:
                stopped_since = None
            elif now - (stopped_since := stopped_since or now) >= WORKER_GONE_SECONDS:
                raise RuntimeError(
                    "No worker is running. Start compute-runner service start or compute-runner worker run"
                )

        return check

    def logs(self, job_id, *, follow=False):
        """Persisted logs of a finished run, a bounded snapshot of an unfinished one, or a stream.

        Following a job that has not been launched yet waits for its launch, as long as a worker runs.
        """
        job = self.get(job_id)
        watch = self._worker_watch()
        # A submitting job already names its run, which may not exist until the provider accepts it.
        while follow and job.state in {"queued", "preparing", "submitting"}:
            watch()
            time.sleep(min(WAIT_STEP_SECONDS, self.config.poll_seconds))
            job = self.get(job_id)
        if not job.remote_ref:
            raise ValueError(f"This job has not been submitted yet ({job.state})")
        provider = self.provider(job.attempts[-1].account)
        if not follow and not job.terminal:
            # Providers may persist logs only after a run ends.
            yield provider.live_log(job.remote_ref)
            return
        yield from provider.logs(job.remote_ref, follow=follow)

    def download(self, job_id):
        return collect_outputs(self.store, self.provider, job_id, strict=self.config.strict)

    def quota(self, account: str | None = None):
        """One account's quota, or every account's by ID."""
        if account is not None:
            return self.provider(account).quota()
        return {item.id: self.provider(item.id).quota() for item in self.config.accounts}

    def worker(self):
        return Worker(self.config, self.provider, self.store, continue_lost=self.reruns.continue_lost)

    def worker_health(self):
        """The worker's last heartbeat, whether one holds the queue now, and the heartbeat's age."""
        return WorkerFiles(self.config.state_dir).health()

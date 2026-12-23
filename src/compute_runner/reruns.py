"""Retries and continuations: new jobs that run finished jobs' saved snapshots again."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .bundle import bundle_manifest, bundle_payload, bundles_dir, snapshot_bundle
from .models import BatchRecord, JobRecord, JobSpec
from .results import derived_root, derived_source, experiment_dir, outputs_dir, run_dir, verified_checkpoint
from .runtime import file_digest

if TYPE_CHECKING:
    from .client import Client


def resume_required(spec: JobSpec) -> JobSpec:
    """The spec with --resume required, as a parameter, an argument, or appended."""
    spec = spec.model_copy(deep=True)
    if "resume" in spec.params:
        spec.params["resume"] = "required"
        return spec
    for index, arg in enumerate(spec.args):
        if arg == "--resume":
            spec.args[index + 1 :] = ["required", *spec.args[index + 2 :]]
            return spec
        if arg.startswith("--resume="):
            spec.args[index] = "--resume=required"
            return spec
    spec.args += ["--resume", "required"]
    return spec


def _checkpoints(job: JobRecord) -> Path:
    """The downloaded KGR_OUTPUT_DIR/checkpoints of a job."""
    return outputs_dir(job) / "checkpoints"


class Reruns:
    """A Client's reruns. Each is the next run of its job's experiment, on the job's account unless
    the request names one, which pins it (D-6); it is queued by the Client's own step (_queue), so a
    request key replays as it does for submissions."""

    def __init__(self, client: Client):
        self.client = client
        self.state_dir = client.config.state_dir

    def retry_jobs(
        self, job_ids, *, request_key: str | None = None, account: str | None = None
    ) -> BatchRecord:
        """Rerun several jobs' saved snapshots as one batch, each on its account unless one is given.

        Atomic: when one of them cannot be rerun, none is queued. A given account pins the reruns;
        without one, each keeps its job's pin.
        """
        if not job_ids:
            raise ValueError("Select at least one job to rerun")
        explicit = account and self.client.config.account(account).id
        # One job keeps the fingerprint single retries always had, so their keys still replay.
        intent = {"retry": job_ids[0] if len(job_ids) == 1 else list(job_ids)}
        return self.client._queue(
            intent,
            request_key,
            explicit,
            lambda: [self._rerun(self.client.get(job_id), explicit) for job_id in job_ids],
        )

    def continue_job(
        self, job_id, *, request_key: str | None = None, account: str | None = None
    ) -> BatchRecord:
        """Resume a stopped resumable run from its last verified checkpoint as its experiment's next run.

        Reuses the job's saved code and inputs, attaches its downloaded KGR_OUTPUT_DIR/checkpoints
        as the input resume (only latest.json and the file it names), and passes --resume required.
        """
        explicit = account and self.client.config.account(account).id
        return self.client._queue(
            {"continue": job_id}, request_key, explicit, lambda: [self._continuation(job_id, explicit)]
        )

    def continue_lost(self, job_id) -> JobRecord:
        """Continue a job whose run was lost, as the worker does with auto_continue on (D-10).

        As continue_job, under the request key auto-continue:JOB, so asking again, such as after a
        worker restart, replays the first continuation. A job that was itself resumed continues
        only from a checkpoint other than the one it got, so runs lost before saving one are not
        continued in a loop.
        """
        job = self.client.get(job_id)
        resumed = [bundle for alias, bundle in job.snapshot["inputs"].items() if alias.upper() == "RESUME"]
        if resumed:
            folder = _checkpoints(job)
            name = verified_checkpoint(folder)
            earlier = bundle_manifest(self.state_dir, resumed[0]["digest"]).get(name)
            if earlier is not None and earlier["sha256"] == file_digest(folder / name):
                raise ValueError(f"It saved no checkpoint since it was resumed from {name}")
        return self.continue_job(job_id, request_key=f"auto-continue:{job_id}").jobs[0]

    def _rerun(self, job: JobRecord, account: str | None) -> JobRecord:
        """A new job running a finished or blocked job's saved snapshot again."""
        if job.outstanding:
            raise ValueError(
                f"An execution of {job.id} may still exist; resolve it before rerunning: {job.url}"
            )
        if not job.terminal and job.state != "blocked":
            raise ValueError(f"Retry accepts a terminal or blocked job only; {job.id} is {job.state}")
        self._check_saved(job)
        spec = job.spec.model_copy(deep=True)
        return self._next_run(job, spec, job.snapshot, self._target(job, spec, account), account)

    def _continuation(self, job_id, account: str | None) -> JobRecord:
        """A new job resuming a stopped job from its downloaded checkpoint."""
        job = self.client.get(job_id)
        if not job.terminal:
            raise ValueError(f"Continue a run after it stops; this one is {job.state}")
        if job.download_state != "complete":
            raise ValueError(
                f"Its outputs are not downloaded yet ({job.download_state}); wait until downloads is complete"
            )
        folder = _checkpoints(job)
        checkpoint = verified_checkpoint(folder)
        self._check_saved(job)
        spec = resume_required(job.spec)
        saved = dict(job.snapshot, inputs=dict(job.snapshot["inputs"]))
        # The checkpoint replaces an input of that name in any casing; both would be KGR_INPUT_RESUME.
        for alias in [alias for alias in spec.inputs if alias.upper() == "RESUME"]:
            del spec.inputs[alias]
            saved["inputs"].pop(alias, None)
        spec.inputs["resume"] = Path(f"job:{job.id}/checkpoints")
        target = self._target(job, spec, account)
        saved["inputs"]["resume"] = snapshot_bundle(
            folder, ["latest.json", checkpoint], bundles_dir(self.state_dir)
        )
        return self._next_run(job, spec, saved, target, account)

    def _target(self, job: JobRecord, spec: JobSpec, account: str | None) -> str:
        """The account a rerun of job runs spec on: account, else job's own; it must accept spec."""
        target = account or self.client.config.account(job.account).id
        self.client.provider(target).check(spec)
        return target

    def _next_run(
        self, job: JobRecord, spec: JobSpec, saved: dict, target: str, account: str | None
    ) -> JobRecord:
        """The rerun of job as the next run of its experiment; a job saved before run folders gets one."""
        folder = run_dir(job)
        experiment = folder.parent if folder else experiment_dir(job.spec, self.client.config)
        return JobRecord.new(spec, saved, target, experiment, job, pinned=bool(account))

    def _check_saved(self, job):
        """Make sure the job's saved bundles are there to run it again, rebuilding released ones."""
        derived = job.derived_inputs
        for bundle in [job.snapshot["source"], *job.snapshot["inputs"].values()]:
            if bundle_payload(self.state_dir, bundle["digest"]).is_file():
                continue
            if bundle["digest"] not in derived:
                raise ValueError("Saved bundle is missing; submit a new workload")
            self._rebuild(job, bundle["digest"])

    def _rebuild(self, job, digest):
        """Make a released bundle again from the job outputs it came from (see bundle.release_bundle)."""
        alias = next(alias for alias, bundle in job.snapshot["inputs"].items() if bundle["digest"] == digest)
        reference = job.derived_inputs[digest]
        found = derived_source(reference, self.client.get)
        records = bundle_manifest(self.state_dir, digest)
        try:
            root = derived_root(found, records)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Input {alias} came from job:{reference}, whose files changed since; submit a new workload"
            ) from error
        snapshot_bundle(root, list(records), bundles_dir(self.state_dir))

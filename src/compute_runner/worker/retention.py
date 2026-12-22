"""Retention: with retention_days set, the worker deletes old local leftovers and job records daily."""

from __future__ import annotations

import logging
import time

from ..bundle import bundle_manifest, bundle_payload, release_bundle
from ..cleanup import Cleanup, JobIndex
from ..results import derived_root, outputs_dir
from .context import Component

logger = logging.getLogger(__name__)
DAY = 86400


class Retention(Component):
    """Once a day: release archives that run folders can rebuild, and, with retention_days set,
    delete what `cleanup --older-than DAYS --delete` would delete locally.

    Remote items stay the user's to delete, so a job's record goes only once a check of every
    account finds none left (see cleanup). Snapshots go once no remaining job uses them.
    """

    def run_due(self) -> None:
        now = time.time()
        if now - float(self.store.meta("retention_at", 0)) < DAY:
            return
        # Saved first: a pass that fails is tried again tomorrow, not every cycle.
        self.store.set_meta("retention_at", now)
        self.heartbeat(stage="retention")
        self.release_rebuildable(now)
        if self.config.retention_days is not None:
            self._delete_old(self.config.retention_days)

    def release_rebuildable(self, now: float) -> int:
        """Release the archives of bundles made from job outputs that no job may need soon; bytes freed.

        Such an archive is a second copy of files in a run folder, such as a checkpoint for a
        continuation, and a retry or continuation rebuilds it from there (see Client). It goes
        once every job using it is collected and only as such an input, a day after it was last
        written, so a rebuild in progress keeps it, and only while every run folder it came from
        still holds its files unchanged. Once one does not, the archive is the only copy and stays.
        """
        index = JobIndex(self.store.list())
        freed, kept = 0, 0
        for digest in {digest for job in index.by_id.values() for digest in job.derived_inputs}:
            payload = bundle_payload(self.config.state_dir, digest)
            if not payload.is_file() or now - payload.stat().st_mtime < DAY:
                continue
            if not all(job.collected and digest in job.derived_inputs for job in index.users(digest)):
                continue
            if self._remakeable(index, digest):
                freed += release_bundle(self.config.state_dir, digest)
            else:
                kept += 1
        if freed:
            logger.info("Released %d bytes of archives that run folders can rebuild", freed)
        if kept:
            logger.info("Kept %d archives that are the only copies: their run folders lost the files", kept)
        return freed

    def _remakeable(self, index: JobIndex, digest: str) -> bool:
        """Whether every job output a bundle was made from still holds its files unchanged, so that a
        retry or continuation could make it again (the check Client._rebuild makes)."""
        records = bundle_manifest(self.config.state_dir, digest)
        for reference in {job.derived_inputs[digest] for job in index.users(digest)}:
            source_id, _, path = reference.partition("/")
            source = index.by_id.get(source_id)
            if source is None:
                return False
            try:
                derived_root(outputs_dir(source) / path, records)
            except (OSError, ValueError):
                return False
        return True

    def _delete_old(self, days: int) -> None:
        planner = Cleanup(self.context, older_than_days=days)
        result = planner.delete([item for item in planner.items() if item.location == "local"])
        if result["deleted"] or result["failed"]:
            logger.info(
                "Retention deleted %d items (%d bytes); %d failed: %s",
                result["deleted"],
                result["bytes"],
                len(result["failed"]),
                result["failed"],
            )

"""Private copies of runs' logs in the state directory, read as bounded tails."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from .models import JobRecord
from .results import RUN_LOG
from .store import atomic_write


def copy_path(state_dir: Path, job_id: str) -> Path:
    """logs/JOB_ID.log in the state directory: the private copy of a job's log."""
    return state_dir / "logs" / f"{job_id}.log"


def downloaded_log(state_dir: Path, job: JobRecord) -> Path | None:
    """The run.log a completed download saved in the job's run folder, else None.

    It holds the whole log, so once it exists the job's private copy would be a second one, and goes.
    """
    path = job.result_dir / RUN_LOG
    if job.download_state != "complete" or not path.is_file():
        return None
    copy_path(state_dir, job.id).unlink(missing_ok=True)
    return path


class LogCache:
    """logs/JOB_ID.log: a run's full log, fetched from its provider only when no current copy exists.

    An unfinished job gets a bounded live snapshot, reused for poll_seconds, the interval at which
    the worker checks the run: on Kaggle a snapshot replays the log for up to 20 seconds.
    A finished job whose outputs are downloaded is read from its run folder's run.log, which the
    download saved, and its copy is dropped. Otherwise first use, refresh, or a copy saved before
    it finished makes one remote read (never follows a stream), and other reads work offline.
    Replacing a copy is atomic, even when the fetch fails.
    """

    def __init__(self, client):
        self.client = client

    def path(self, job_id: str) -> Path:
        return copy_path(self.client.config.state_dir, job_id)

    def tail(
        self, job_id: str, *, lines: int, max_bytes: int, refresh: bool = False, snapshot: bool = True
    ) -> dict | None:
        """At most lines lines and max_bytes UTF-8 bytes from the end of a job's log, and the copy's facts.

        snapshot=False takes no live snapshot of an unfinished job: its copy serves however old it is
        (cached_at says when it was saved), and None means it has none.
        """
        job = self.client.get(job_id)
        live = job.remote_ref is not None and not job.terminal
        source = self._source(job, refresh=refresh, live=live, fetch=snapshot or not live)
        if source is None:
            return None
        path, fetched = source
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            stream.seek(max(0, stat.st_size - max_bytes))
            text = _last_lines(stream.read(max_bytes), lines)
        size = len(text.encode("utf-8"))
        return dict(
            id=job.id,
            text=text,
            bytes=size,
            total_bytes=stat.st_size,
            truncated=size < stat.st_size,
            path=str(path),
            fetched=fetched,
            cached_at=stat.st_mtime,
            live=live,
        )

    def _source(self, job: JobRecord, *, refresh: bool, live: bool, fetch: bool) -> tuple[Path, bool] | None:
        """The file to read, and whether it was fetched from the provider now; None when it may not be
        fetched and no copy exists."""
        if not refresh and (downloaded := downloaded_log(self.client.config.state_dir, job)):
            return downloaded, False
        cached = self.path(job.id)
        if not fetch:
            return (cached, False) if cached.is_file() else None
        if not refresh and self._current(job, cached, live=live):
            return cached, False
        chunks = (chunk.encode() for chunk in self.client.logs(job.id, follow=False))
        atomic_write(cached, chunks, check_space=True)
        return cached, True

    def _current(self, job: JobRecord, path: Path, *, live: bool) -> bool:
        """Whether the copy may be read instead of the provider: a live snapshot for poll_seconds,
        and a finished job's log once it was saved after the job finished."""
        try:
            saved = path.stat().st_mtime
        except FileNotFoundError:
            return False
        if live:
            return time.time() - saved < self.client.config.poll_seconds
        return job.finished_at is None or saved >= job.finished_at


def _last_lines(data: bytes, count: int) -> str:
    """The last count lines of data, split on "\\n" only so progress-bar "\\r" updates do not use them up.

    Undecodable bytes are dropped, such as a character split at the leading byte boundary.
    """
    decoded = data.decode("utf-8", errors="ignore")
    return "".join(re.findall(r"[^\n]*\n|[^\n]+", decoded)[-count:])

"""The worker's files in the state directory, outside the queue database."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from ..files import atomic_json, try_lock
from ..runtime import read_json


class WorkerFiles:
    """worker.lock keeps a second worker out, worker.json is its heartbeat, and jobs/ID/download.lock
    lets one process at a time collect a job's outputs. A lock is released when its process dies; a
    shared database could hold the same claims as leased rows."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = root / "worker.lock"
        self.beat = root / "worker.json"

    @contextmanager
    def worker_lock(self):
        with self.lock.open("a+") as lock:
            # Health probes hold this lock for an instant; do not mistake one for a worker.
            for _ in range(20):
                if try_lock(lock):
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("A worker already owns this state directory")
            yield

    def heartbeat(self, **extra):
        atomic_json(self.beat, dict(pid=os.getpid(), timestamp=time.time(), **extra))

    def health(self) -> dict:
        """The last heartbeat, whether a worker holds the lock now, and the heartbeat's age."""
        info = read_json(self.beat, {})
        with self.lock.open("a+") as lock:
            running = not try_lock(lock)
        return info | {
            "running": running,
            "heartbeat_age_seconds": time.time() - info["timestamp"] if "timestamp" in info else None,
        }

    @contextmanager
    def download_claim(self, job_id):
        """Yield whether this process may collect the job's outputs now; one collector per job."""
        folder = self.root / "jobs" / job_id
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (folder / "download.lock").open("a+") as lock:
            yield try_lock(lock)

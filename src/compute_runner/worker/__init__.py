"""The worker: the one scheduler that launches, follows and collects every account's jobs.

capacity: each account's slots and discovered runs. datasets: attaching or copying datasets.
preparation: uploads before launch. submission: launching attempts. polling: following runs.
dispatch: placing pending jobs, with failover. placement: where jobs not pinned to an account start,
by estimates. downloads: collecting outputs. state_files: the worker's lock, heartbeat and download
claims. loop: the Worker.
"""

from .capacity import DISCOVERY, Capacity, Discovery, DiscoveryFile, waiting_for_capacity
from .downloads import collect_outputs
from .loop import Worker
from .state_files import WorkerFiles

__all__ = [
    "DISCOVERY",
    "Capacity",
    "Discovery",
    "DiscoveryFile",
    "Worker",
    "WorkerFiles",
    "collect_outputs",
    "waiting_for_capacity",
]

"""Writing the runner's own files safely: atomic replacement, durable renames, locks and JSON.

Shared by the queue, the adapters, the CLI and the results code; none of it touches the queue.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import shutil
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)
LOW_DISK_FRACTION = 0.10
DISK_WRITE_HEADROOM = 16 * 1024 * 1024
_LOW_DISK_DEVICES = set()
_LOW_DISK_LOCK = threading.Lock()


def try_lock(stream) -> bool:
    """Take an exclusive lock without waiting; closing the file releases it."""
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _disk_status(path: Path):
    usage = shutil.disk_usage(path.parent)
    device = path.parent.stat().st_dev
    low = usage.total > 0 and usage.free / usage.total < LOW_DISK_FRACTION
    with _LOW_DISK_LOCK:
        warned = device in _LOW_DISK_DEVICES
        if low:
            _LOW_DISK_DEVICES.add(device)
        else:
            _LOW_DISK_DEVICES.discard(device)
    if low and not warned:
        logger.warning(
            "Low disk space for %s: %.1f%% free (%s of %s bytes)",
            path,
            usage.free / usage.total * 100,
            usage.free,
            usage.total,
        )
    return usage


def _require_disk_space(path: Path, required: int):
    usage = _disk_status(path)
    needed = required + DISK_WRITE_HEADROOM
    if usage.free < needed:
        raise OSError(
            errno.ENOSPC,
            f"Insufficient disk space: need {needed} bytes including write headroom, have {usage.free}",
            str(path),
        )
    return usage


def atomic_write(path: Path, data, *, check_space=False, expected_bytes=None):
    """Privately replace path with bytes or byte chunks. A failure midway keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if expected_bytes is not None:
        if type(expected_bytes) is not int or expected_bytes < 0:
            raise ValueError("expected_bytes must be a nonnegative integer")
        _require_disk_space(path, expected_bytes)
    elif check_space:
        _require_disk_space(path, 0)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            os.chmod(temporary, 0o600)
            for chunk in [data] if isinstance(data, bytes) else data:
                if check_space:
                    _require_disk_space(path, len(chunk))
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_folder(path.parent)
        if check_space or expected_bytes is not None:
            _disk_status(path)
    finally:
        temporary.unlink(missing_ok=True)


def sync_folder(folder: Path) -> None:
    """Make a rename inside folder durable: the folder's entry, not only the file, reaches the disk."""
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def file_lock(path: Path):
    """Hold an exclusive lock for a read-modify-write of path; other holders wait.

    The lock is a separate hidden file beside path, so replacing path atomically keeps it valid.
    """
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(path.with_name(f".{path.name}.lock"), "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def json_bytes(value) -> bytes:
    """How the state directory writes JSON files: indented UTF-8."""
    return json.dumps(value, indent=2, ensure_ascii=False).encode()


def atomic_json(path: Path, value, *, if_changed=False) -> bool:
    """Write value as JSON; with if_changed, only when the file holds something else. True when written."""
    data = json_bytes(value)
    if if_changed:
        with contextlib.suppress(OSError):
            if path.read_bytes() == data:
                return False
    atomic_write(path, data)
    return True

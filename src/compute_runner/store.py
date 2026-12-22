"""Transactional shared state. Only the worker performs remote mutations."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .models import COLLECTED, MOVABLE, TERMINAL, BatchRecord, Config, JobRecord, slim_snapshot
from .paths import application_dir, run_folder, run_number
from .runtime import json_digest

logger = logging.getLogger(__name__)
LOW_DISK_FRACTION = 0.10
# The version of Store._compact this queue's records went through.
COMPACTED = 2
DISK_WRITE_HEADROOM = 16 * 1024 * 1024
_LOW_DISK_DEVICES = set()
_LOW_DISK_LOCK = threading.Lock()


def config_path() -> Path:
    return application_dir("CONFIG") / "config.json"


def try_lock(stream) -> bool:
    """Take an exclusive lock without waiting; closing the file releases it."""
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def load_config() -> Config:
    path = config_path()
    return Config.model_validate_json(path.read_text()) if path.exists() else Config()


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


def _compact_json(value, *, sort_keys=False) -> str:
    """A record as the queue stores it: compact UTF-8, as pydantic writes it.

    sort_keys makes it canonical, so equal values are equal text, as usage rows' params must be.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)


# A usage summary's fields (see runtime.Usage) that its row keeps as JSON detail; the sample
# series stays in the run folder.
USAGE_DETAIL = (
    "method",
    "mean_cores",
    "peak_cores",
    "phases",
    "gpus",
    "limits",
    "charged_peak_bytes",
    "oom_kills",
    "final",
)
# What the views read of a usage row besides its detail: the attempt, then its figures (seconds and
# bytes).
USAGE_COLUMNS = (
    "attempt",
    "account",
    "state",
    "cause",
    "seconds",
    "setup_seconds",
    "cpu_seconds",
    "memory_peak",
    "gpu_memory_peak",
)


def _figure(value):
    """A measured number, or None: the summary is written on the machine, where the workload could
    overwrite it with anything, and must not stop its outputs from being collected."""
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _shaped(value, kind):
    """value if it is of kind (dict or list), else an empty one; see _figure."""
    return value if isinstance(value, kind) else kind()


def params_key(params: dict) -> str:
    """A job's parameters as usage rows keep them, so estimates find runs with equal parameters."""
    return _compact_json(params, sort_keys=True)


# The usage rows estimates learn from (D-5): runs that succeeded, whose usage record is final and
# measured the workload phase.
HISTORY = "state='succeeded' AND json_extract(detail,'$.final')=1 AND seconds IS NOT NULL"
# A bundle call shorter than this found the bundle on the account rather than transferring it, so
# it times no upload.
MIN_UPLOAD_SECONDS = 1.0


def _newest(table: str, columns: str, where: str) -> str:
    """A subquery of table's rows that match where, with each account's rows numbered n from its newest."""
    return (
        f"(SELECT account,{columns},ROW_NUMBER() OVER "
        f"(PARTITION BY account ORDER BY recorded_at DESC,rowid DESC) AS n FROM {table} WHERE {where})"
    )


def vacuum(db) -> None:
    """Give the pages freed by deleted rows back to the file system.

    Best effort: it needs the database to itself for a moment, and waits for other connections.
    """
    try:
        db.execute("VACUUM")
    except sqlite3.OperationalError as error:
        logger.warning("Could not compact the queue database: %s", error)


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = root / "queue.sqlite3"
        self._local = threading.local()
        with self.connection() as db:
            self._migrate(db)
        os.chmod(self.db, 0o600)

    @staticmethod
    def _migrate(db):
        """Create the schema, or upgrade an older one; a newer schema is refused."""
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT OR IGNORE INTO meta VALUES ('schema_version', '1');
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, created REAL NOT NULL, state TEXT NOT NULL, record TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS job_state ON jobs(state, created);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
                timestamp REAL NOT NULL, state TEXT NOT NULL, detail TEXT
            );
        """)
        version = db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
        # 3: job records name an account; 4: run folders, output receipts and dataset copies;
        # 5: records without file lists, which older versions read; 6: usage history and machine
        # profiles, and attempts that may be lost, which version 5 cannot load; 7: upload times and
        # each run's start delay, for estimates (D-5), a usage column version 6 cannot insert
        # into. Older versions must not open newer queues.
        if version not in {"1", "2", "3", "4", "5", "6", "7"}:
            raise RuntimeError(f"Unsupported state schema {version}; do not open with this version")
        db.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS batches (
                id TEXT PRIMARY KEY, created REAL NOT NULL,
                request_key TEXT UNIQUE, fingerprint TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_jobs (
                batch_id TEXT NOT NULL, job_id TEXT NOT NULL UNIQUE, position INTEGER NOT NULL,
                PRIMARY KEY (batch_id, position)
            );
            CREATE INDEX IF NOT EXISTS event_job ON events(job_id, id);
            CREATE TABLE IF NOT EXISTS runs (
                experiment TEXT NOT NULL, number INTEGER NOT NULL, job_id TEXT NOT NULL UNIQUE,
                PRIMARY KEY (experiment, number)
            );
            CREATE TABLE IF NOT EXISTS outputs (
                job_id TEXT NOT NULL, name TEXT NOT NULL,
                bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, PRIMARY KEY (job_id, name)
            );
            CREATE TABLE IF NOT EXISTS dataset_copies (
                source TEXT PRIMARY KEY, digest TEXT NOT NULL, bytes INTEGER NOT NULL,
                created REAL NOT NULL
            );
            -- The worker selects by these every cycle; without them each selection parses every record.
            CREATE INDEX IF NOT EXISTS job_download
                ON jobs(state, IFNULL(json_extract(record,'$.download_state'),'pending'));
            CREATE INDEX IF NOT EXISTS job_account ON jobs(lower(json_extract(record,'$.account')));
            CREATE TABLE IF NOT EXISTS machines (
                id INTEGER PRIMARY KEY, account TEXT NOT NULL, digest TEXT NOT NULL,
                profile TEXT NOT NULL, first_seen REAL NOT NULL, last_seen REAL NOT NULL,
                UNIQUE (account, digest)
            );
            -- One row per attempt whose usage was downloaded. Rows outlive their job records,
            -- because estimates need the history; the sample series stays in the run folder.
            CREATE TABLE IF NOT EXISTS usage (
                job_id TEXT NOT NULL, attempt INTEGER NOT NULL, account TEXT NOT NULL,
                machine INTEGER REFERENCES machines(id), name TEXT NOT NULL, params TEXT NOT NULL,
                source TEXT NOT NULL, pool TEXT NOT NULL, state TEXT NOT NULL, cause TEXT,
                recorded_at REAL NOT NULL, seconds REAL, setup_seconds REAL, cpu_seconds REAL,
                memory_peak INTEGER, gpu_memory_peak INTEGER, detail TEXT NOT NULL, start_delay REAL,
                PRIMARY KEY (job_id, attempt)
            );
            CREATE INDEX IF NOT EXISTS usage_name ON usage(name, account);
            -- Bundles each account holds, and how long making each available took (D-5).
            CREATE TABLE IF NOT EXISTS uploads (
                account TEXT NOT NULL, digest TEXT NOT NULL, bytes INTEGER NOT NULL,
                seconds REAL NOT NULL, recorded_at REAL NOT NULL, PRIMARY KEY (account, digest)
            );
            UPDATE meta SET value='7' WHERE key='schema_version';
            COMMIT;
        """)
        if "path" in {row[1] for row in db.execute("PRAGMA table_info(outputs)")}:
            # Schema 5: a receipt's path follows from its name (see results.OutputSink.place).
            db.execute("ALTER TABLE outputs DROP COLUMN path")
            db.commit()
        db.execute("BEGIN IMMEDIATE")
        if "start_delay" not in {row[1] for row in db.execute("PRAGMA table_info(usage)")}:
            # Schema 7; appended last, as in a new queue's table, so rows insert alike in both.
            db.execute("ALTER TABLE usage ADD COLUMN start_delay REAL")
        db.execute("COMMIT")
        if int(Store.meta_value(db, "compacted", 0)) < COMPACTED:
            Store._compact(db)

    @staticmethod
    def meta_value(db, key, default=None):
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    @staticmethod
    def _compact(db):
        """Once per queue and compaction version, slim job records (see slim_snapshot).

        1: input file lists, and each job's latest event only; 2: source file lists. The space
        freed goes back to the file system. Records are edited as JSON, so one this version cannot
        load is slimmed too.
        """
        db.execute("BEGIN IMMEDIATE")
        if int(Store.meta_value(db, "compacted", 0)) < COMPACTED:
            for job_id, text in db.execute("SELECT id,record FROM jobs").fetchall():
                record = json.loads(text)
                snapshot = record.get("snapshot", {})
                if (slim := slim_snapshot(snapshot)) is not snapshot:
                    record["snapshot"] = slim
                    db.execute("UPDATE jobs SET record=? WHERE id=?", (_compact_json(record), job_id))
            db.execute("DELETE FROM events WHERE id NOT IN (SELECT MAX(id) FROM events GROUP BY job_id)")
            db.execute("INSERT OR REPLACE INTO meta VALUES ('compacted',?)", (str(COMPACTED),))
        db.execute("COMMIT")
        vacuum(db)

    @contextmanager
    def connection(self):
        """This thread's connection to the queue, committed when the outermost block ends.

        One connection per thread and process, kept open: opening one per call made every call pay
        for a connection, a schema read and a WAL checkpoint. A block opened inside another joins its
        transaction rather than committing it early.
        """
        local = self._local
        if getattr(local, "pid", None) != os.getpid():  # A forked child must not share the parent's.
            local.db, local.depth, local.pid = sqlite3.connect(self.db, timeout=30), 0, os.getpid()
            local.db.execute("PRAGMA synchronous=FULL")
        db = local.db
        local.depth += 1
        try:
            yield db
            if local.depth == 1:
                db.commit()
        except BaseException:
            if local.depth == 1:
                db.rollback()
            raise
        finally:
            local.depth -= 1

    @staticmethod
    def _event(db, job, detail):
        """Record that a job changed; only its latest event is kept, the only one changes() reads.

        AUTOINCREMENT never reuses an ID, so cursors stay valid after older events go.
        """
        db.execute("DELETE FROM events WHERE job_id=?", (job.id,))
        db.execute(
            "INSERT INTO events(job_id,timestamp,state,detail) VALUES(?,?,?,?)",
            (job.id, time.time(), job.state, detail),
        )

    @staticmethod
    def _batch(db, batch_id, *, replayed=False):
        row = db.execute("SELECT created FROM batches WHERE id=?", (batch_id,)).fetchone()
        if not row:
            raise KeyError(f"No batch {batch_id}")
        rows = db.execute(
            "SELECT j.record FROM batch_jobs b JOIN jobs j ON j.id=b.job_id "
            "WHERE b.batch_id=? ORDER BY b.position",
            (batch_id,),
        ).fetchall()
        return BatchRecord(
            id=batch_id,
            created_at=row[0],
            replayed=replayed,
            jobs=[JobRecord.load(row[0]) for row in rows],
        )

    @classmethod
    def _request(cls, db, request_key, fingerprint):
        if request_key is None:
            return None
        row = db.execute("SELECT id,fingerprint FROM batches WHERE request_key=?", (request_key,)).fetchone()
        if row:
            if row[1] != fingerprint:
                raise ValueError("Request key already belongs to a different request; use a new key")
            removed = db.execute(
                "SELECT COUNT(*) FROM batch_jobs b LEFT JOIN jobs j ON j.id=b.job_id "
                "WHERE b.batch_id=? AND j.id IS NULL",
                (row[0],),
            ).fetchone()[0]
            # Replaying would otherwise return an incomplete batch, or tempt a caller to run it again.
            if removed:
                raise ValueError(f"The jobs of request {request_key} were removed by cleanup; use a new key")
            return cls._batch(db, row[0], replayed=True)
        return None

    def request(self, request_key, fingerprint):
        with self.connection() as db:
            db.execute("BEGIN")
            return self._request(db, request_key, fingerprint)

    def add_batch(self, batch: BatchRecord, *, request_key, fingerprint, experiments=None):
        """Commit a batch; jobs listed in experiments ({job ID: folder}) get their run folder now.

        Snapshots happen before this transaction. No job is visible to the worker
        until the entire batch and its idempotency receipt have committed.
        """
        created = []
        try:
            with self.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                previous = self._request(db, request_key, fingerprint)
                if previous is not None:
                    return previous
                db.execute(
                    "INSERT INTO batches VALUES (?,?,?,?)",
                    (batch.id, batch.created_at, request_key, fingerprint),
                )
                for position, job in enumerate(batch.jobs):
                    if experiments and job.id in experiments:
                        self._number(db, job, experiments[job.id], created)
                    db.execute(
                        "INSERT INTO jobs VALUES (?,?,?,?)",
                        (job.id, job.created_at, job.state, job.model_dump_json()),
                    )
                    self._event(db, job, "submitted locally")
                    db.execute("INSERT INTO batch_jobs VALUES (?,?,?)", (batch.id, job.id, position))
        except BaseException:
            # The batch did not commit; neither do the run folders it reserved, which are still empty.
            for folder in created:
                with contextlib.suppress(OSError):
                    folder.rmdir()
            raise
        return batch

    @staticmethod
    def _number(db, job, experiment: Path, created: list):
        """Give a new job the next run number in its experiment folder, and create that run's folder.

        Inside the batch transaction, so submitters to one queue never share a number. Folders
        on disk count too, and the folder is created under a lock in the experiment folder, so
        queues of other state directories writing to the same experiment cannot share one either.
        The new folder, still empty, is appended to created as soon as it exists.
        """
        experiment.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (experiment / ".lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            row = db.execute("SELECT MAX(number) FROM runs WHERE experiment=?", (str(experiment),)).fetchone()
            seen = [run_number(path.name) for path in experiment.iterdir()]
            job.run = max([row[0] or 0, *(number for number in seen if number is not None)]) + 1
            job.result_dir = experiment / run_folder(job.run, job.created_at)
            job.result_dir.mkdir(mode=0o700)
            created.append(job.result_dir)
        db.execute("INSERT INTO runs VALUES (?,?,?)", (str(experiment), job.run, job.id))

    def experiment(self, folder: Path) -> list[JobRecord]:
        """The jobs numbered in an experiment folder, by run number."""
        with self.connection() as db:
            rows = db.execute(
                "SELECT j.record FROM runs r JOIN jobs j ON j.id=r.job_id "
                "WHERE r.experiment=? ORDER BY r.number",
                (str(folder),),
            ).fetchall()
        return [JobRecord.load(row[0]) for row in rows]

    def output_receipts(self, job_id) -> dict:
        """Outputs already saved for a job: {remote name: {bytes, sha256}}."""
        with self.connection() as db:
            rows = db.execute("SELECT name,bytes,sha256 FROM outputs WHERE job_id=?", (job_id,)).fetchall()
        return {name: dict(bytes=size, sha256=digest) for name, size, digest in rows}

    def record_output(self, job_id, name, *, bytes, sha256):
        with self.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO outputs(job_id,name,bytes,sha256) VALUES (?,?,?,?)",
                (job_id, name, bytes, sha256),
            )

    def record_usage(self, job: JobRecord, attempt_number: int, usage: dict) -> None:
        """Keep what an attempt measured (a runtime.Usage summary) with the fields that group similar
        runs: name, params, source digest and pool. Its machine's profile is kept once per account.

        seconds is the workload phase, setup_seconds the phases before it; gpu_memory_peak sums the
        run's GPUs; start_delay is the time from the provider accepting the run to reporting it
        running (its queue and boot), on the worker's clock. Recording an attempt again replaces its row.
        """
        attempt = next(attempt for attempt in job.attempts if attempt.number == attempt_number)
        known = attempt.accepted_at is not None and attempt.running_at is not None
        phases = {name: _figure(value) for name, value in _shaped(usage.get("phases"), dict).items()}
        setup = [value for name, value in phases.items() if name != "workload" and value is not None]
        gpus = [
            _figure(_shaped(gpu, dict).get("memory_peak_bytes")) for gpu in _shaped(usage.get("gpus"), list)
        ]
        gpus = [peak for peak in gpus if peak is not None]
        profile = _shaped(usage.get("machine"), dict)
        now = time.time()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            machine = self._machine(db, attempt.account, profile, now) if profile else None
            db.execute(
                "INSERT OR REPLACE INTO usage VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job.id,
                    attempt.number,
                    attempt.account,
                    machine,
                    job.spec.name,
                    params_key(job.spec.params),
                    job.snapshot["source"]["digest"],
                    job.pool,
                    job.state,
                    attempt.cause,
                    now,
                    phases.get("workload"),
                    sum(setup) if setup else None,
                    _figure(usage.get("cpu_seconds")),
                    _figure(usage.get("memory_peak_bytes")),
                    sum(gpus) if gpus else None,
                    _compact_json({key: usage[key] for key in USAGE_DETAIL if key in usage}, sort_keys=True),
                    attempt.running_at - attempt.accepted_at if known else None,
                ),
            )

    @staticmethod
    def _machine(db, account: str, profile: dict, now: float) -> int:
        """The row of the account's machine with this profile, added or marked seen now."""
        return db.execute(
            "INSERT INTO machines(account,digest,profile,first_seen,last_seen) VALUES (?,?,?,?,?) "
            "ON CONFLICT(account,digest) DO UPDATE SET last_seen=excluded.last_seen RETURNING id",
            (account, json_digest(profile), _compact_json(profile, sort_keys=True), now, now),
        ).fetchall()[0][0]

    def usage(self, job_id) -> list[dict]:
        """What each of a job's downloaded attempts measured, oldest first: USAGE_COLUMNS, the
        row's detail, and the machine's profile."""
        columns = ",".join("u." + name for name in USAGE_COLUMNS)
        with self.connection() as db:
            rows = db.execute(
                f"SELECT {columns},u.detail,m.profile FROM usage u LEFT JOIN machines m ON m.id=u.machine "
                "WHERE u.job_id=? ORDER BY u.attempt",
                (job_id,),
            ).fetchall()
        return [
            dict(zip(USAGE_COLUMNS, row, strict=False))
            | json.loads(row[-2])
            | {"machine": json.loads(row[-1] or "null")}
            for row in rows
        ]

    def machine_memory(self) -> dict[str, int]:
        """The most memory any run on each account could use: the largest memory_bytes among its
        machine profiles. A profile is a run's view, which a job's memory limit or a provider's
        session type can make smaller than the machine (see runtime.Usage)."""
        with self.connection() as db:
            rows = db.execute(
                "SELECT account,MAX(json_extract(profile,'$.memory_bytes')) FROM machines "
                "GROUP BY account HAVING MAX(json_extract(profile,'$.memory_bytes')) IS NOT NULL"
            ).fetchall()
        return dict(rows)

    def machine_profiles(self) -> dict[str, dict]:
        """Each account's machine as its runs recorded it: the newest profile's CPU model and Python,
        with the most cores and memory any run on that CPU model could use, as machine_memory takes
        them, since a job's limits shrink its view. Profiles of another CPU model are of a machine
        the account no longer reaches (own reasoning)."""
        with self.connection() as db:
            rows = db.execute("SELECT account,profile FROM machines ORDER BY last_seen,id").fetchall()
        profiles = {}
        for account, text in rows:
            profiles.setdefault(account, []).append(json.loads(text))
        found = {}
        for account, seen in profiles.items():
            newest = seen[-1]
            same = [profile for profile in seen if profile.get("cpu_model") == newest.get("cpu_model")]
            largest = {
                key: max((profile[key] for profile in same if profile.get(key) is not None), default=None)
                for key in ("cores", "memory_bytes")
            }
            found[account] = largest | {key: newest.get(key) for key in ("cpu_model", "python")}
        return found

    # Readers for estimates (see estimates.py); each is one query.

    def history(self, name: str, pool: str) -> list[dict]:
        """The HISTORY rows of one workload name and pool, newest first, with what categories compare."""
        columns = ("account", "params", "source", "seconds", "memory_peak", "gpu_memory_peak")
        with self.connection() as db:
            rows = db.execute(
                f"SELECT {','.join(columns)} FROM usage WHERE name=? AND pool=? AND {HISTORY} "
                "ORDER BY recorded_at DESC,rowid DESC",
                (name, pool),
            ).fetchall()
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def group_means(self, pool: str) -> list[tuple[str, str, str, str, float]]:
        """(name, params, source, account, mean seconds) over the HISTORY rows of a pool: what speed
        factors compare."""
        with self.connection() as db:
            return db.execute(
                f"SELECT name,params,source,account,AVG(seconds) FROM usage WHERE pool=? AND {HISTORY} "
                "GROUP BY name,params,source,account",
                (pool,),
            ).fetchall()

    def setup_times(self, pool: str, recent: int) -> dict[str, tuple[float | None, float | None]]:
        """Per account, the mean setup_seconds and mean start_delay of its newest HISTORY rows of a pool
        (at most recent of them, any name); None where none of them has the figure."""
        rows = _newest("usage", "setup_seconds,start_delay", f"pool=? AND {HISTORY}")
        with self.connection() as db:
            found = db.execute(
                f"SELECT account,AVG(setup_seconds),AVG(start_delay) FROM {rows} WHERE n<=? GROUP BY account",
                (pool, recent),
            ).fetchall()
        return {account: (setup, delay) for account, setup, delay in found}

    def record_upload(self, account: str, digest: str, *, bytes: int, seconds: float) -> None:
        """Note that the account holds a bundle, and how long making it available took.

        A call shorter than MIN_UPLOAD_SECONDS only found the bundle there, so it keeps a row
        that timed a transfer.
        """
        with self.connection() as db:
            db.execute(
                "INSERT INTO uploads VALUES (?,?,?,?,?) ON CONFLICT(account,digest) DO UPDATE SET "
                "bytes=excluded.bytes,seconds=excluded.seconds,recorded_at=excluded.recorded_at "
                "WHERE excluded.seconds>=?",
                (account, digest, bytes, seconds, time.time(), MIN_UPLOAD_SECONDS),
            )

    def uploaded(self, account: str, digests) -> set[str]:
        """Which of the digests the account holds, as far as record_upload saw."""
        digests = list(digests)
        if not digests:
            return set()
        marks = ",".join("?" * len(digests))
        with self.connection() as db:
            rows = db.execute(
                f"SELECT digest FROM uploads WHERE account=? AND digest IN ({marks})", [account, *digests]
            ).fetchall()
        return {row[0] for row in rows}

    def upload_rates(self, recent: int) -> dict[str, float]:
        """Each account's upload rate in bytes per second: the bytes over the seconds of its newest
        timed uploads (at least MIN_UPLOAD_SECONDS; at most recent of them)."""
        rows = _newest("uploads", "bytes,seconds", "seconds>=?")
        with self.connection() as db:
            found = db.execute(
                f"SELECT account,SUM(bytes)/SUM(seconds) FROM {rows} WHERE n<=? "
                "GROUP BY account HAVING SUM(bytes)>0",
                (MIN_UPLOAD_SECONDS, recent),
            ).fetchall()
        return dict(found)

    def dataset_copy(self, source) -> dict | None:
        """The local bundle made from a provider dataset version, if one was made."""
        with self.connection() as db:
            row = db.execute("SELECT digest,bytes FROM dataset_copies WHERE source=?", (source,)).fetchone()
        return dict(digest=row[0], bytes=row[1]) if row else None

    def save_dataset_copy(self, source, *, digest, bytes):
        with self.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO dataset_copies VALUES (?,?,?,?)", (source, digest, bytes, time.time())
            )

    def meta(self, key, default=None):
        with self.connection() as db:
            return self.meta_value(db, key, default)

    def set_meta(self, key, value):
        """Save a setting of the queue; an unchanged value is not written again."""
        with self.connection() as db:
            if self.meta_value(db, key) != str(value):
                db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))

    @contextmanager
    def download_claim(self, job_id):
        """Yield whether this process may collect the job's outputs now; one collector per job.

        A lock file in the state directory, released if the process dies. A shared database
        could hold the same claim as a leased row.
        """
        folder = self.root / "jobs" / job_id
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (folder / "download.lock").open("a+") as lock:
            yield try_lock(lock)

    def batch(self, batch_id):
        with self.connection() as db:
            db.execute("BEGIN")
            return self._batch(db, batch_id)

    def resolve_id(self, prefix):
        return self.resolve_ids([prefix])[0]

    def resolve_ids(self, prefixes):
        """Resolve unambiguous job ID prefixes using one connection."""
        if not all(prefixes):
            raise ValueError("A job ID is required")
        result = []
        with self.connection() as db:
            for prefix in prefixes:
                rows = db.execute(
                    "SELECT id FROM jobs WHERE substr(id,1,?)=? LIMIT 2", (len(prefix), prefix)
                ).fetchall()
                if len(rows) != 1:
                    raise ValueError(f"Expected one matching job for {prefix}; found {len(rows)}")
                result.append(rows[0][0])
        return result

    @staticmethod
    def _filters(db, batch_id=None, job_ids=None, states=None, account=None, pool=None):
        clauses, args = [], []
        if account is not None:
            clauses.append("lower(json_extract(j.record,'$.account'))=lower(?)")
            args.append(account)
        if pool is not None:
            clauses.append("json_extract(j.record,'$.spec.gpu')=?")
            args.append(int(pool == "gpu"))
        if batch_id is not None:
            if not db.execute("SELECT 1 FROM batches WHERE id=?", (batch_id,)).fetchone():
                raise KeyError(f"No batch {batch_id}")
            clauses.append("j.id IN (SELECT job_id FROM batch_jobs WHERE batch_id=?)")
            args.append(batch_id)
        if job_ids is not None:
            for job_id in job_ids:
                if not db.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
                    raise KeyError(f"No job {job_id}")
            clauses.append("j.id IN (" + ",".join("?" for _ in job_ids) + ")")
            args.extend(job_ids)
        if states is not None:
            clauses.append("j.state IN (" + ",".join("?" for _ in states) + ")")
            args.extend(states)
        return " AND ".join(clauses) or "1", args

    def page(
        self,
        *,
        batch_id=None,
        job_ids=None,
        states=None,
        account=None,
        pool=None,
        limit=20,
        offset=0,
        newest_first=False,
    ):
        """Counts by state over the selection, and one page of it; limit=-1 reads every job.

        A batch lists in submission order; otherwise by creation time, oldest first unless
        newest_first. account and pool ("cpu" or "gpu") narrow the selection.
        """
        with self.connection() as db:
            db.execute("BEGIN")
            where, args = self._filters(db, batch_id, job_ids, states, account, pool)
            counts = dict(
                db.execute(
                    f"SELECT j.state,COUNT(*) FROM jobs j WHERE {where} GROUP BY j.state", args
                ).fetchall()
            )
            if batch_id:
                order = "(SELECT position FROM batch_jobs b WHERE b.job_id=j.id)"
            else:
                order = "j.created DESC,j.id DESC" if newest_first else "j.created,j.id"
            rows = db.execute(
                f"SELECT j.record FROM jobs j WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return counts, [JobRecord.load(row[0]) for row in rows]

    def changes(self, *, after=0, batch_id=None, limit=20):
        """Coalesced current states, not historical records. Cursor and rows share a snapshot."""
        with self.connection() as db:
            db.execute("BEGIN")
            where, args = self._filters(db, batch_id)
            # The highest ID ever given, which stays when that event's job is removed.
            high = db.execute(
                "SELECT COALESCE((SELECT seq FROM sqlite_sequence WHERE name='events'),0)"
            ).fetchone()[0]
            if after > high:
                raise ValueError(
                    "Cursor is ahead of this queue; use the original state directory or reset to 0"
                )
            rows = db.execute(
                f"SELECT MAX(e.id),j.record FROM events e JOIN jobs j ON j.id=e.job_id "
                f"WHERE e.id>? AND {where} GROUP BY j.id ORDER BY MAX(e.id) LIMIT ?",
                [after, *args, limit + 1],
            ).fetchall()
            more = len(rows) > limit
            rows = rows[:limit]
            cursor = rows[-1][0] if more else high
        return cursor, more, [JobRecord.load(row[1]) for row in rows]

    def get(self, job_id: str) -> JobRecord:
        with self.connection() as db:
            row = db.execute("SELECT record FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(f"No job {job_id}")
        return JobRecord.load(row[0])

    def list(self, states=None, *, account=None, pool=None) -> list[JobRecord]:
        return self.page(states=states, account=account, pool=pool, limit=-1)[1]

    def uncollected(self) -> list[JobRecord]:
        """Finished jobs, oldest first, whose outputs are neither saved nor unwanted (see COLLECTED).

        Read every cycle, so the selection happens in SQL rather than over the whole history.
        """
        states, collected = sorted(TERMINAL), sorted(COLLECTED)
        with self.connection() as db:
            rows = db.execute(
                f"SELECT record FROM jobs WHERE state IN ({','.join('?' * len(states))}) "
                # Records saved before download states load as pending.
                "AND IFNULL(json_extract(record,'$.download_state'),'pending') "
                f"NOT IN ({','.join('?' * len(collected))}) ORDER BY created,id",
                [*states, *collected],
            ).fetchall()
        return [JobRecord.load(row[0]) for row in rows]

    def forget(self, job_ids) -> list[str]:
        """Remove finished jobs' records, events and output receipts; return the IDs removed.

        Their run numbers stay, so a number is never given twice, and so do their batch entries,
        so replaying their request key is refused rather than run again. Their usage rows stay
        too: estimates need the history. See cleanup, "record".
        """
        terminal = ",".join("?" * len(TERMINAL))
        removed = []
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            for job_id in job_ids:
                deleted = db.execute(
                    f"DELETE FROM jobs WHERE id=? AND state IN ({terminal})", (job_id, *sorted(TERMINAL))
                ).rowcount
                if deleted:
                    db.execute("DELETE FROM events WHERE job_id=?", (job_id,))
                    db.execute("DELETE FROM outputs WHERE job_id=?", (job_id,))
                    removed.append(job_id)
        if removed:
            with self.connection() as db:
                vacuum(db)
        return removed

    def counts_by_account(self) -> dict[str, dict[str, int]]:
        """How many jobs each account has in each state: {account: {state: count}}."""
        with self.connection() as db:
            rows = db.execute(
                "SELECT json_extract(record,'$.account'),state,COUNT(*) FROM jobs GROUP BY 1,2"
            ).fetchall()
        found = {}
        for account, state, count in rows:
            found.setdefault(account, {})[state] = count
        return found

    def attention(self, limit: int) -> tuple[int, list[JobRecord]]:
        """Jobs waiting on someone, newest first: (how many, at most limit of them).

        Blocked jobs, jobs needing attention, failed downloads, and pending jobs another account
        could start (the failover policy asks first).
        """
        where = (
            "state IN ('blocked','needs_attention') OR json_extract(record,'$.download_state')='error' "
            "OR (state IN ('queued','preparing') AND json_extract(record,'$.suggested_account') IS NOT NULL)"
        )
        with self.connection() as db:
            db.execute("BEGIN")
            total = db.execute(f"SELECT COUNT(*) FROM jobs WHERE {where}").fetchone()[0]
            rows = db.execute(
                f"SELECT record FROM jobs WHERE {where} ORDER BY created DESC,id DESC LIMIT ?", (limit,)
            ).fetchall()
        return total, [JobRecord.load(row[0]) for row in rows]

    def batch_positions(self, job_ids) -> dict[str, tuple[str, int]]:
        """Each listed job's batch and its place there: {job ID: (batch ID, position)}."""
        if not job_ids:
            return {}
        marks = ",".join("?" for _ in job_ids)
        with self.connection() as db:
            rows = db.execute(
                f"SELECT job_id,batch_id,position FROM batch_jobs WHERE job_id IN ({marks})", list(job_ids)
            ).fetchall()
        return {job_id: (batch_id, position) for job_id, batch_id, position in rows}

    def update(self, job_id: str, *, expected=None, **changes) -> JobRecord | None:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                raise KeyError(job_id)
            job = JobRecord.load(row[0])
            if expected is not None and job.state not in expected:
                return None
            previous = self._observable(job)
            raw = job.model_dump(mode="json")
            raw.update(changes, updated_at=time.time())
            job = JobRecord.model_validate(raw)
            db.execute(
                "UPDATE jobs SET state=?,record=? WHERE id=?", (job.state, job.model_dump_json(), job.id)
            )
            if previous != self._observable(job):
                self._event(db, job, job.error or job.wait_reason or job.download_state)
            return job

    def place(
        self, job_id: str, account: str, reason: str, *, transfer=None, pinned=None
    ) -> JobRecord | None:
        """Put a job that has no remote run on another account; None if it changed meanwhile.

        Requeueing also stops a preparation in progress, whose updates expect "preparing".
        transfer, when given, sets whether its datasets may be copied there, and pinned whether
        placement may move it again (D-6).
        """
        given = {"transfer": transfer, "pinned": pinned}
        changes = {key: value for key, value in given.items() if value is not None}
        return self.update(
            job_id,
            expected=MOVABLE,
            account=account,
            state="queued",
            # Uploads and attached datasets belong to the previous account; copies stay cached locally.
            upload_refs={},
            transfers={},
            suggested_account=None,
            suggested_transfer=False,
            error=None,
            wait_reason=reason,
            next_action_at=0,
            **changes,
        )

    @staticmethod
    def _observable(job):
        return (
            job.state,
            job.account,
            job.suggested_account,
            job.suggested_transfer,
            job.remote_state,
            job.wait_reason,
            job.error,
            job.download_state,
            job.download_error,
            job.attempts,
            job.finished_at,
        )

    @contextmanager
    def worker_lock(self):
        with (self.root / "worker.lock").open("a+") as lock:
            # Health probes hold this lock for an instant; do not mistake one for a worker.
            for _ in range(20):
                if try_lock(lock):
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("A worker already owns this state directory")
            yield

    def heartbeat(self, **extra):
        atomic_json(self.root / "worker.json", dict(pid=os.getpid(), timestamp=time.time(), **extra))

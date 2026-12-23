"""Transactional shared state. Only the worker performs remote mutations."""

from __future__ import annotations

import contextlib
import fcntl
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .models import COLLECTED, HALTED, MOVABLE, PENDING, TERMINAL, BatchRecord, JobRecord
from .paths import run_folder, run_number
from .schema import meta_value, migrate, vacuum


def _marks(values) -> str:
    """SQL placeholders for values, as in IN (?,?,?)."""
    return ",".join("?" * len(values))


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = root / "queue.sqlite3"
        self._local = threading.local()
        migrate(self)
        os.chmod(self.db, 0o600)

    @contextmanager
    def connection(self):
        """This thread's connection to the queue, in autocommit mode: a statement outside a
        transaction() commits on its own, and one inside joins it.

        One connection per thread and process, kept open: opening one per call made every call pay
        for a connection, a schema read and a WAL checkpoint. Transactions begin only in
        transaction(), never implicitly; VACUUM and executescript need the connection outside one.
        """
        local = self._local
        if getattr(local, "pid", None) != os.getpid():  # A forked child must not share the parent's.
            local.db = sqlite3.connect(self.db, timeout=30, isolation_level=None)
            local.db.execute("PRAGMA synchronous=FULL")
            local.depth, local.write, local.pid = 0, False, os.getpid()
        yield local.db

    @contextmanager
    def transaction(self, *, write: bool = False):
        """A transaction on this thread's connection; yields the connection.

        The outermost block begins it, and commits it when it ends or rolls it back on an error.
        write begins it IMMEDIATE, so it holds the write lock from the start and cannot fail to get
        it halfway; otherwise it is deferred, and its reads share one snapshot.

        A block inside another joins that transaction through a savepoint: nothing it writes
        commits before the outermost block ends, and an error inside it undoes its own changes as it
        propagates. A write block inside a read one is refused with RuntimeError: SQLite would
        upgrade the read at its first write, which in WAL mode fails at once when another
        connection wrote since the read began (own knowledge). Begin the outer block with write=True.
        """
        with self.connection() as db:
            local = self._local
            outer = local.depth == 0
            if write and not (outer or local.write):
                raise RuntimeError("A write cannot join a read transaction; begin the outer one to write")
            savepoint = f"nested{local.depth}"
            db.execute(("BEGIN IMMEDIATE" if write else "BEGIN") if outer else f"SAVEPOINT {savepoint}")
            local.write = write if outer else local.write
            local.depth += 1
            try:
                yield db
                db.execute("COMMIT" if outer else f"RELEASE {savepoint}")
            except BaseException:
                if db.in_transaction:  # Some errors make SQLite roll the transaction back itself.
                    db.execute("ROLLBACK" if outer else f"ROLLBACK TO {savepoint}")
                    if not outer:
                        db.execute(f"RELEASE {savepoint}")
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
        with self.transaction() as db:
            return self._request(db, request_key, fingerprint)

    def add_batch(self, batch: BatchRecord, *, request_key, fingerprint, experiments=None):
        """Commit a batch; jobs listed in experiments ({job ID: folder}) get their run folder now.

        Snapshots happen before this transaction. No job is visible to the worker
        until the entire batch and its idempotency receipt have committed.
        """
        created = []
        try:
            with self.transaction(write=True) as db:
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
            return meta_value(db, key, default)

    def set_meta(self, key, value):
        """Save a setting of the queue; an unchanged value is not written again."""
        with self.connection() as db:
            if meta_value(db, key) != str(value):
                db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))

    def batch(self, batch_id):
        with self.transaction() as db:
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
            clauses.append(f"j.id IN ({_marks(job_ids)})")
            args.extend(job_ids)
        if states is not None:
            clauses.append(f"j.state IN ({_marks(states)})")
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
        with self.transaction() as db:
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
        with self.transaction() as db:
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
                f"SELECT record FROM jobs WHERE state IN ({_marks(states)}) "
                # Records saved before download states load as pending.
                "AND IFNULL(json_extract(record,'$.download_state'),'pending') "
                f"NOT IN ({_marks(collected)}) ORDER BY created,id",
                [*states, *collected],
            ).fetchall()
        return [JobRecord.load(row[0]) for row in rows]

    def forget(self, job_ids) -> list[str]:
        """Remove finished jobs' records, events and output receipts; return the IDs removed.

        Their run numbers stay, so a number is never given twice, and so do their batch entries,
        so replaying their request key is refused rather than run again. Their usage rows stay
        too: estimates need the history. See cleanup, "record".
        """
        terminal = sorted(TERMINAL)
        removed = []
        with self.transaction(write=True) as db:
            for job_id in job_ids:
                deleted = db.execute(
                    f"DELETE FROM jobs WHERE id=? AND state IN ({_marks(terminal)})", (job_id, *terminal)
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
        halted, pending = sorted(HALTED), sorted(PENDING)
        where = (
            f"state IN ({_marks(halted)}) OR json_extract(record,'$.download_state')='error' "
            f"OR (state IN ({_marks(pending)}) AND json_extract(record,'$.suggested_account') IS NOT NULL)"
        )
        with self.transaction() as db:
            total = db.execute(f"SELECT COUNT(*) FROM jobs WHERE {where}", [*halted, *pending]).fetchone()[0]
            rows = db.execute(
                f"SELECT record FROM jobs WHERE {where} ORDER BY created DESC,id DESC LIMIT ?",
                [*halted, *pending, limit],
            ).fetchall()
        return total, [JobRecord.load(row[0]) for row in rows]

    def batch_positions(self, job_ids) -> dict[str, tuple[str, int]]:
        """Each listed job's batch and its place there: {job ID: (batch ID, position)}."""
        if not job_ids:
            return {}
        with self.connection() as db:
            rows = db.execute(
                f"SELECT job_id,batch_id,position FROM batch_jobs WHERE job_id IN ({_marks(job_ids)})",
                list(job_ids),
            ).fetchall()
        return {job_id: (batch_id, position) for job_id, batch_id, position in rows}

    def update(self, job_id: str, *, expected=None, **changes) -> JobRecord | None:
        with self.transaction(write=True) as db:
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

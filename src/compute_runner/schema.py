"""The queue database's schema: every table, the usage history's too, so one migration moves the
whole queue to a version; and the one-time compaction of its records."""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import TYPE_CHECKING

from .models import slim_snapshot

if TYPE_CHECKING:
    from .store import Store

logger = logging.getLogger(__name__)
# The version of _compact this queue's records went through.
COMPACTED = 2


def compact_json(value, *, sort_keys=False) -> str:
    """A record as the queue stores it: compact UTF-8, as pydantic writes it.

    sort_keys makes it canonical, so equal values are equal text, as usage rows' params must be.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)


def vacuum(db) -> None:
    """Give the pages freed by deleted rows back to the file system.

    Best effort: it needs the database to itself for a moment, and waits for other connections.
    """
    try:
        db.execute("VACUUM")
    except sqlite3.OperationalError as error:
        logger.warning("Could not compact the queue database: %s", error)


def meta_value(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def migrate(store: Store) -> None:
    """Create the schema over store's connections, or upgrade an older one; a newer one is refused."""
    with store.connection() as db:
        _create(db)
    with store.transaction(write=True) as db:
        if "path" in {row[1] for row in db.execute("PRAGMA table_info(outputs)")}:
            # Schema 5: a receipt's path follows from its name (see results.OutputSink.place).
            db.execute("ALTER TABLE outputs DROP COLUMN path")
        if "start_delay" not in {row[1] for row in db.execute("PRAGMA table_info(usage)")}:
            # Schema 7; appended last, as in a new queue's table, so rows insert alike in both.
            db.execute("ALTER TABLE usage ADD COLUMN start_delay REAL")
    if int(store.meta("compacted", 0)) < COMPACTED:
        _compact(store)


def _create(db):
    """Create the tables and indexes a queue lacks, once its schema is known not to be newer.

    Outside any transaction: executescript commits an open one before it runs (Python's
    sqlite3), so the script that must be atomic begins and commits its own.
    """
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


def _compact(store: Store):
    """Once per queue and compaction version, slim job records (see slim_snapshot).

    1: input file lists, and each job's latest event only; 2: source file lists. The space
    freed goes back to the file system. Records are edited as JSON, so one this version cannot
    load is slimmed too.
    """
    with store.transaction(write=True) as db:
        if int(meta_value(db, "compacted", 0)) < COMPACTED:
            for job_id, text in db.execute("SELECT id,record FROM jobs").fetchall():
                record = json.loads(text)
                snapshot = record.get("snapshot", {})
                if (slim := slim_snapshot(snapshot)) is not snapshot:
                    record["snapshot"] = slim
                    db.execute("UPDATE jobs SET record=? WHERE id=?", (compact_json(record), job_id))
            db.execute("DELETE FROM events WHERE id NOT IN (SELECT MAX(id) FROM events GROUP BY job_id)")
            db.execute("INSERT OR REPLACE INTO meta VALUES ('compacted',?)", (str(COMPACTED),))
    with store.connection() as db:
        vacuum(db)

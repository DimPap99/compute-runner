"""What runs measured and what accounts hold, kept for estimates (D-4, D-5).

The usage, machines and uploads tables of the queue database. They are created with the rest of
its schema (schema.migrate), so one migration moves the whole queue to a version.
"""

from __future__ import annotations

import json
import time

from .models import JobRecord
from .runtime import json_digest
from .schema import compact_json
from .store import Store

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
# The usage rows estimates learn from (D-5): runs that succeeded, whose usage record is final and
# measured the workload phase.
HISTORY = "state='succeeded' AND json_extract(detail,'$.final')=1 AND seconds IS NOT NULL"
# A bundle call shorter than this found the bundle on the account rather than transferring it, so
# it times no upload.
MIN_UPLOAD_SECONDS = 1.0


def _figure(value):
    """A measured number, or None: the summary is written on the machine, where the workload could
    overwrite it with anything, and must not stop its outputs from being collected."""
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _shaped(value, kind):
    """value if it is of kind (dict or list), else an empty one; see _figure."""
    return value if isinstance(value, kind) else kind()


def params_key(params: dict) -> str:
    """A job's parameters as usage rows keep them, so estimates find runs with equal parameters."""
    return compact_json(params, sort_keys=True)


def _newest(table: str, columns: str, where: str) -> str:
    """A subquery of table's rows that match where, with each account's rows numbered n from its newest."""
    return (
        f"(SELECT account,{columns},ROW_NUMBER() OVER "
        f"(PARTITION BY account ORDER BY recorded_at DESC,rowid DESC) AS n FROM {table} WHERE {where})"
    )


class UsageHistory:
    """The usage, machines and uploads tables, over a Store's connections and transactions.

    It keeps no state of its own, so any number of them may share one Store.
    """

    def __init__(self, store: Store):
        self.store = store

    # Writers ----------------------------------------------------------------------------------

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
        with self.store.transaction(write=True) as db:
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
                    compact_json({key: usage[key] for key in USAGE_DETAIL if key in usage}, sort_keys=True),
                    attempt.running_at - attempt.accepted_at if known else None,
                ),
            )

    @staticmethod
    def _machine(db, account: str, profile: dict, now: float) -> int:
        """The row of the account's machine with this profile, added or marked seen now."""
        return db.execute(
            "INSERT INTO machines(account,digest,profile,first_seen,last_seen) VALUES (?,?,?,?,?) "
            "ON CONFLICT(account,digest) DO UPDATE SET last_seen=excluded.last_seen RETURNING id",
            (account, json_digest(profile), compact_json(profile, sort_keys=True), now, now),
        ).fetchall()[0][0]

    def record_upload(self, account: str, digest: str, *, bytes: int, seconds: float) -> None:
        """Note that the account holds a bundle, and how long making it available took.

        A call shorter than MIN_UPLOAD_SECONDS only found the bundle there, so it keeps a row
        that timed a transfer.
        """
        with self.store.connection() as db:
            db.execute(
                "INSERT INTO uploads VALUES (?,?,?,?,?) ON CONFLICT(account,digest) DO UPDATE SET "
                "bytes=excluded.bytes,seconds=excluded.seconds,recorded_at=excluded.recorded_at "
                "WHERE excluded.seconds>=?",
                (account, digest, bytes, seconds, time.time(), MIN_UPLOAD_SECONDS),
            )

    # Readers for people and agents ------------------------------------------------------------

    def usage(self, job_id) -> list[dict]:
        """What each of a job's downloaded attempts measured, oldest first: USAGE_COLUMNS, the
        row's detail, and the machine's profile."""
        columns = ",".join("u." + name for name in USAGE_COLUMNS)
        with self.store.connection() as db:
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

    def machine_profiles(self) -> dict[str, dict]:
        """Each account's machine as its runs recorded it: the newest profile's CPU model and Python,
        with the most cores and memory any run on that machine could use. A profile is a run's view,
        which a job's limits or a provider's session type can make smaller than the machine (see
        runtime.Usage).

        The machine is the one the account reaches now: its profiles carry the newest profile's CPU
        model, and profiles of another CPU model are of a machine it no longer reaches (own
        reasoning). machine_memory follows the same rule."""
        with self.store.connection() as db:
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

    def machine_memory(self) -> dict[str, int]:
        """The most memory any run on each account's machine could use, where a run measured it: the
        memory_bytes of machine_profiles, whose rule says which machine the account reaches now."""
        memory = {account: profile["memory_bytes"] for account, profile in self.machine_profiles().items()}
        return {account: size for account, size in memory.items() if size is not None}

    # Readers for estimates (see estimates.py); each is one query ------------------------------

    def runs(self, name: str, pool: str) -> list[dict]:
        """The HISTORY rows of one workload name and pool, newest first, with what categories compare."""
        columns = ("account", "params", "source", "seconds", "memory_peak", "gpu_memory_peak")
        with self.store.connection() as db:
            rows = db.execute(
                f"SELECT {','.join(columns)} FROM usage WHERE name=? AND pool=? AND {HISTORY} "
                "ORDER BY recorded_at DESC,rowid DESC",
                (name, pool),
            ).fetchall()
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def group_means(self, pool: str) -> list[tuple[str, str, str, str, float]]:
        """(name, params, source, account, mean seconds) over the HISTORY rows of a pool: what speed
        factors compare."""
        with self.store.connection() as db:
            return db.execute(
                f"SELECT name,params,source,account,AVG(seconds) FROM usage WHERE pool=? AND {HISTORY} "
                "GROUP BY name,params,source,account",
                (pool,),
            ).fetchall()

    def setup_times(self, pool: str, recent: int) -> dict[str, tuple[float | None, float | None]]:
        """Per account, the mean setup_seconds and mean start_delay of its newest HISTORY rows of a pool
        (at most recent of them, any name); None where none of them has the figure."""
        rows = _newest("usage", "setup_seconds,start_delay", f"pool=? AND {HISTORY}")
        with self.store.connection() as db:
            found = db.execute(
                f"SELECT account,AVG(setup_seconds),AVG(start_delay) FROM {rows} WHERE n<=? GROUP BY account",
                (pool, recent),
            ).fetchall()
        return {account: (setup, delay) for account, setup, delay in found}

    def uploaded(self, account: str, digests) -> set[str]:
        """Which of the digests the account holds, as far as record_upload saw."""
        digests = list(digests)
        if not digests:
            return set()
        marks = ",".join("?" * len(digests))
        with self.store.connection() as db:
            rows = db.execute(
                f"SELECT digest FROM uploads WHERE account=? AND digest IN ({marks})", [account, *digests]
            ).fetchall()
        return {row[0] for row in rows}

    def upload_rates(self, recent: int) -> dict[str, float]:
        """Each account's upload rate in bytes per second: the bytes over the seconds of its newest
        timed uploads (at least MIN_UPLOAD_SECONDS; at most recent of them)."""
        rows = _newest("uploads", "bytes,seconds", "seconds>=?")
        with self.store.connection() as db:
            found = db.execute(
                f"SELECT account,SUM(bytes)/SUM(seconds) FROM {rows} WHERE n<=? "
                "GROUP BY account HAVING SUM(bytes)>0",
                (MIN_UPLOAD_SECONDS, recent),
            ).fetchall()
        return dict(found)

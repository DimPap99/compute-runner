"""Expected run time, setup, upload and peak memory of a job on an account, from earlier runs (D-5).

The history is the usage rows of runs of the job's pool that succeeded with a final usage record
(store.HISTORY). Runs are grouped into categories of similar jobs, as Smith98 groups them by
templates (PDF pp. 2-3); the category with the narrowest interval gives the estimate (PDF p. 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache, partial
from itertools import permutations
from statistics import fmean, median, stdev

from .store import params_key

# The newest runs a category uses: Smith98 (PDF p. 4) bounds the history to recent events but
# reports no length that works, so 20 is D-5's choice. Setup times and upload rates use as many.
RECENT = 20
# The fewest runs that make a category: Smith98, PDF p. 13.
MIN_RUNS = 2
# The interval holds one new run with 90% probability by Chebyshev's theorem: 1 - 1/k² = 0.9
# (Smith98, PDF pp. 3 and 13).
K = math.sqrt(10)
# Gauss-Seidel passes for the speed factors; with a handful of accounts they settle within a few
# (own reasoning).
PASSES = 20
# Categories from specific to general (D-5): what a category's runs share with the job besides its
# name and pool. Those without "account" take runs of every account, scaled by speed factors.
CATEGORIES = (
    ("name+params+source+account", ("params", "source", "account")),
    ("name+params+account", ("params", "account")),
    ("name+account", ("account",)),
    ("name+params", ("params",)),
    ("name", ()),
)


@dataclass(frozen=True)
class Estimate:
    account: str
    # Expected seconds of the workload phase on the account, and the interval for one run.
    seconds: float
    low: float
    high: float
    # How many runs the chosen category used, and which category it is (see CATEGORIES).
    runs: int
    category: str
    # Expected seconds before the workload starts there, and to upload what it lacks; 0 when unknown.
    setup: float
    upload: float
    memory_peak: int | None
    gpu_memory_peak: int | None

    @property
    def total(self) -> float:
        return self.upload + self.setup + self.seconds


def time_factors(groups) -> dict[str, float]:
    """How long each account takes relative to the others: seconds on account a correspond to
    seconds × f(b) / f(a) on account b.

    groups gives, for each workload (name, params and source), each account's mean seconds. Every
    pair of accounts that ran one workload says log f(a) − log f(b) ≈ log(mean_a / mean_b); a few
    Gauss-Seidel passes solve these in the least-squares sense. Accounts linked by such pairs form
    a group, and each group is normalised on its own so that its factors' geometric mean is 1: two
    groups that never ran a common workload have no known relation, so each counts as equally fast
    on average. Accounts that share no workload with another are left out: callers take f = 1 for
    the same reason. All own reasoning: Smith98's traces are one machine each, so the paper never
    carries runs between them.
    """
    pairs = {}
    for means in groups:
        timed = [account for account, mean in means.items() if mean > 0]
        for a, b in permutations(timed, 2):
            pairs.setdefault(a, []).append((b, math.log(means[a] / means[b])))
    logs = dict.fromkeys(pairs, 0.0)
    for _ in range(PASSES):
        for account, ratios in pairs.items():
            logs[account] = fmean(logs[other] + ratio for other, ratio in ratios)
    factors = {}
    for group in _linked(pairs):
        centre = fmean(logs[account] for account in group)
        factors.update({account: math.exp(logs[account] - centre) for account in group})
    return factors


def _linked(pairs) -> list[set[str]]:
    """The groups of accounts that pairs links, directly or through others."""
    groups, seen = [], set()
    for start in pairs:
        if start in seen:
            continue
        group, todo = set(), [start]
        while todo:
            account = todo.pop()
            if account not in group:
                group.add(account)
                todo.extend(other for other, _ in pairs[account])
        seen |= group
        groups.append(group)
    return groups


def _bundles(job) -> list[tuple[str | None, int]]:
    """The bundles a job uploads to its account, as (digest, bytes): its inputs, its dataset copies
    (a preview has none yet) and its source unless it is a single file (see Provider.bundles_for).
    A preview's bundles are not snapshotted yet, so their digest is None."""
    found = [*job.snapshot["inputs"].values(), *getattr(job, "transfers", {}).values()]
    if not job.snapshot["single_file"]:
        found.append(job.snapshot["source"])
    return [(bundle["digest"], bundle["bytes"]) for bundle in found]


def _peak(rows, key) -> int | None:
    """The largest figure of the rows, not the mean, and unscaled: running out of memory ends a run,
    while an overestimate only delays it (D-5, own reasoning)."""
    return max((row[key] for row in rows if row[key] is not None), default=None)


class Estimator:
    """Estimates from the usage history (D-5). Make one per dispatch cycle or per request: it reads
    the history it needs once and caches it."""

    def __init__(self, store, config):
        self.accounts = {account.id for account in config.accounts}
        self._history = cache(store.history)
        self._group_means = cache(store.group_means)
        self._setup_times = cache(partial(store.setup_times, recent=RECENT))
        self._rates = cache(partial(store.upload_rates, recent=RECENT))
        self._uploaded = cache(store.uploaded)
        self._factors = cache(self._read_factors)

    def estimate(self, job, account: str) -> Estimate | None:
        """The job's figures on the account; None when no category has MIN_RUNS runs.

        job is a JobRecord, or anything with the same spec, snapshot and pool (a preview).
        """
        run = self._run(job, account)
        if run is None:
            return None
        return Estimate(
            account, **run, setup=self._setup(job.pool, account), upload=self._upload(job, account)
        )

    def remaining(self, job, now: float) -> float | None:
        """Seconds until an active job frees its slot on its latest attempt's account; None without
        an estimate.

        The estimate minus the time it took so far, counting setup too until the provider reports it
        running; once it outlives that, the interval's top; once it outlives that too, as long again
        as it took, since run times are heavy-tailed (own knowledge: D-5 raises an outlived estimate,
        and the paper behind that idea could not be obtained).
        """
        attempt = job.attempts[-1]
        found = self.estimate(job, attempt.account)
        if found is None:
            return None
        elapsed = now - (attempt.running_at or attempt.accepted_at or attempt.started_at)
        ahead = 0.0 if attempt.running_at else found.setup  # Still to come before the workload.
        bounds = (ahead + found.seconds, ahead + found.high)
        return next((bound - elapsed for bound in bounds if bound > elapsed), elapsed)

    def _run(self, job, account: str) -> dict | None:
        """The run figures of the job's category with the narrowest interval; on a tie, the more
        specific category (D-5). Runs of other accounts are scaled to this one by speed factors."""
        factors = self._factors(job.pool)
        target = factors.get(account, 1.0)
        want = {
            "params": params_key(job.spec.params),
            "source": job.snapshot["source"]["digest"],
            "account": account,
        }
        rows = self._history(job.spec.name, job.pool)
        best = None
        for category, keys in CATEGORIES:
            chosen = [row for row in rows if all(row[key] == want[key] for key in keys)][:RECENT]
            if len(chosen) < MIN_RUNS:
                continue
            seconds = [row["seconds"] * (target / factors.get(row["account"], 1.0)) for row in chosen]
            spread = stdev(seconds)
            if best is None or spread < best[0]:
                best = (spread, category, chosen, seconds)
        if best is None:
            return None
        spread, category, chosen, seconds = best
        mean = fmean(seconds)
        return dict(
            seconds=mean,
            low=max(0.0, mean - K * spread),
            high=mean + K * spread,
            runs=len(chosen),
            category=category,
            memory_peak=_peak(chosen, "memory_peak"),
            gpu_memory_peak=_peak(chosen, "gpu_memory_peak"),
        )

    def _read_factors(self, pool: str) -> dict[str, float]:
        """time_factors over the pool's workloads; each pool has its own speeds (D-5)."""
        groups = {}
        for name, params, source, account, mean in self._group_means(pool):
            groups.setdefault((name, params, source), {})[account] = mean
        return time_factors(groups.values())

    def _setup(self, pool: str, account: str) -> float:
        """Seconds before the workload starts: the mean of the setup phases (start, install, restore)
        plus the mean time from the provider accepting a run to running it, over the account's recent
        runs of the pool, whatever their name (own reasoning: a provider's queue and boot belong to
        the account, not to the workload; installs, which do depend on it, are averaged in too)."""
        return sum(mean for mean in self._setup_times(pool).get(account, ()) if mean is not None)

    def _upload(self, job, account: str) -> float:
        """Seconds to upload the job's bundles that the account does not hold yet, at its upload rate."""
        bundles = _bundles(job)
        held = self._uploaded(account, frozenset(digest for digest, _ in bundles if digest))
        size = sum(size for digest, size in bundles if digest is None or digest not in held)
        rate = self._rate(account)
        return size / rate if size and rate else 0.0

    def _rate(self, account: str) -> float | None:
        """The account's upload rate; without one, the median of the configured accounts' rates, as
        a link of unknown speed is taken as a typical one (own reasoning); None without any."""
        rates = self._rates()
        if account in rates:
            return rates[account]
        others = [rate for other, rate in rates.items() if other in self.accounts]
        return median(others) if others else None

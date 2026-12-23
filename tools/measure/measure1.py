"""Store and agent timings on a copy of a queue (docs/measurements.md, "Data audit").

Usage: python measure1.py STATE_DIR, a state directory holding a copy of the queue: the script
writes to it (store.update, heartbeat). The run of 2026-12-22 used scratchpad/state and measured
HEAD a83f0a4.

It does not run on today's code: JobRecord has had no last_polled_at since e917596, so the
store.update that sets it is refused, and the heartbeat is no longer the store's (worker.WorkerFiles).
"""

import json
import sys
import time
from pathlib import Path

from compute_runner.client import Client
from compute_runner.models import Config, JobRecord

S = Path(sys.argv[1])
c = Client(config=Config(state_dir=S))
st = c.store


def t(label, f, n=5):
    best = 1e9
    for _ in range(n):
        a = time.perf_counter()
        r = f()
        best = min(best, time.perf_counter() - a)
    print(f"{label}: {best * 1000:.1f} ms")
    return r


jobs = t("store.list() all 494 (parse)", lambda: st.list())
t("store.uncollected()", st.uncollected)
t("store.list(ACTIVE)", lambda: st.list({"submitting", "remote_queued", "running", "needs_attention"}))
j = jobs[0]
t("store.get one", lambda: st.get(j.id), 20)
t(
    "JobRecord.model_validate_json avg",
    lambda: [JobRecord.model_validate_json(x.model_dump_json()) for x in jobs[:100]],
    3,
)
t("store.meta", lambda: st.meta("views_cursor"), 20)
# update cost (fsync) on a terminal job: change last_polled_at only
t("store.update (no event)", lambda: st.update(j.id, last_polled_at=time.time()), 10)
t("heartbeat", lambda: st.heartbeat(state="running", stage="idle"), 10)
ag = c.agent()
for name, f in [
    ("status limit=20", lambda: ag.status(limit=20)),
    ("status limit=100", lambda: ag.status(limit=100)),
    ("overview", lambda: ag.overview()),
    ("changes after=0 limit=20", lambda: ag.changes(after=0, limit=20)),
    ("health", lambda: {"worker": ag.health()}),
]:
    r = f()
    s = json.dumps(r, ensure_ascii=False, separators=(",", ":"))
    print(
        f"{name}: {len(s)} bytes",
        (
            f"per job "
            f"{(len(s)) / max(1, len(r.get('jobs', r.get('attention', {}).get('jobs', []) or [1]))):.0f}"
            if "jobs" in r
            else ""
        ),
    )
r = ag.status(limit=20)
one = r["jobs"][0]
print(json.dumps(one, indent=0)[:1500])
print({k: len(json.dumps(v)) for k, v in one.items()})

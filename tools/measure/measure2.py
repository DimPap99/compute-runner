"""Source file lists in job records (docs/measurements.md, "Data audit").

Usage: python measure2.py QUEUE_COPY, a copy of queue.sqlite3. The run of 2026-12-22 used db/q.sqlite3
and measured HEAD a83f0a4.

It does not run on today's code: since e917596 JobRecord refuses the keys of records written before
it, such as last_polled_at, and records written since hold no source file lists to count.
"""

import json
import sqlite3
import sys
import time

from compute_runner.models import JobRecord

db = sqlite3.connect(sys.argv[1])
recs = [r[0] for r in db.execute("select record from jobs")]


def slim(t):
    d = json.loads(t)
    d["snapshot"]["source"] = {k: v for k, v in d["snapshot"]["source"].items() if k != "files"}
    return json.dumps(d, separators=(",", ":"))


slims = [slim(r) for r in recs]
for label, rs in (("full", recs), ("no source files", slims)):
    best = 9
    for _ in range(5):
        a = time.perf_counter()
        [JobRecord.model_validate_json(r) for r in rs]
        best = min(best, time.perf_counter() - a)
    best2 = 9
    for _ in range(5):
        a = time.perf_counter()
        [JobRecord.model_validate_json(r).model_dump_json() for r in rs]
        best2 = min(best2, time.perf_counter() - a)
    print(
        f"{label}: bytes {sum(map(len, rs))} avg {sum(map(len, rs)) / len(rs):.0f}; "
        f"parse 494 {best * 1000:.1f} ms; parse+dump {best2 * 1000:.1f} ms"
    )
# distinct source manifests
d = [json.loads(r)["snapshot"]["source"] for r in recs]
uniq = {x["digest"]: len(json.dumps(x["files"], separators=(",", ":"))) for x in d}
print("distinct source digests", len(uniq), "bytes if stored once", sum(uniq.values()))

"""Worker selection cost (docs/measurements.md, "Data audit").

Usage: python measure5.py QUEUE_COPY, a copy of queue.sqlite3. The run of 2026-12-22 used db/q.sqlite3.
It imports nothing from the package, so its figures depend on the queue copy only: records written
since e917596 hold no source file lists, so on such a copy the full and slim records are the same.
"""

import json
import sqlite3
import sys
import time

src = sqlite3.connect(sys.argv[1])
rows = src.execute("select id,created,state,record from jobs").fetchall()


def slim(t):
    d = json.loads(t)
    d["snapshot"]["source"] = {k: v for k, v in d["snapshot"]["source"].items() if k != "files"}
    return json.dumps(d, separators=(",", ":"))


m = sqlite3.connect(":memory:")
for name, f in (("full", lambda t: t), ("slim", slim)):
    m.execute(f"create table {name}(id text primary key, created real, state text, record text)")
    # 20x replicate to simulate ~10k jobs
    m.executemany(
        f"insert into {name} values (?,?,?,?)",
        [(f"{i}-{r[0]}", r[1], r[2], f(r[3])) for i in range(20) for r in rows],
    )
q = (
    "select record from {t} where state in ('cancelled','failed','succeeded') "
    "and ifnull(json_extract(record,'$.download_state'),'pending') not in ('complete','disabled')"
)
for t in ("full", "slim"):
    best = 9
    for _ in range(3):
        a = time.perf_counter()
        m.execute(q.format(t=t)).fetchall()
        best = min(best, time.perf_counter() - a)
    print(f"uncollected() query over {len(rows) * 20} jobs, {t} records: {best * 1000:.0f} ms")
m.execute("create table col(id text primary key, created real, state text, download_state text, record text)")
m.executemany(
    "insert into col values (?,?,?,?,?)",
    [(f"{i}-{r[0]}", r[1], r[2], json.loads(r[3])["download_state"], r[3]) for i in range(20) for r in rows],
)
m.execute("create index col_dl on col(download_state) where download_state not in ('complete','disabled')")
a = time.perf_counter()
m.execute(
    "select record from col where state in ('cancelled','failed','succeeded') "
    "and download_state not in ('complete','disabled')"
).fetchall()
print(f"with a download_state column + partial index: {(time.perf_counter() - a) * 1000:.2f} ms")

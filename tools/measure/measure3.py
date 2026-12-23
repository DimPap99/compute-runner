"""Store query timings on a copy of a queue (docs/measurements.md, "Data audit").

Usage: python measure3.py STATE_DIR ACCOUNT: a state directory holding a copy of the queue, and an
account of that queue for the account filter. The run of 2026-12-22 used scratchpad/state and
measured HEAD a83f0a4. Opening the copy migrates it to the running version's schema.
"""

import sqlite3
import sys
import time
from pathlib import Path

from compute_runner.client import Client
from compute_runner.models import Config
from compute_runner.store import Store

S = Path(sys.argv[1])
ACCOUNT = sys.argv[2]
c = Client(config=Config(state_dir=S))
st = c.store


def t(label, f, n=5):
    best = 9
    for _ in range(n):
        a = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - a)
    print(f"{label}: {best * 1000:.1f} ms")


t("counts_by_account (json_extract all rows)", st.counts_by_account)
t("attention(10)", lambda: st.attention(10))
t("page account filter limit 20", lambda: st.page(account=ACCOUNT, limit=20))
t("page no filter limit 20", lambda: st.page(limit=20, newest_first=True))
t("Store() open (migrate on every process start)", lambda: Store(S))
t("agent overview", lambda: c.agent().overview())
# json_extract cost on slim vs full
db = sqlite3.connect(S / "queue.sqlite3")
t(
    "raw: json_extract account over all rows",
    lambda: db.execute("select count(*) from jobs where json_extract(record,'$.account')='x'").fetchone(),
)
t("raw: state column filter", lambda: db.execute("select count(*) from jobs where state='x'").fetchone())

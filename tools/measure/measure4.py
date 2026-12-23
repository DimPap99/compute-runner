"""Size of agent status (docs/measurements.md, "Data audit").

Usage: python measure4.py STATE_DIR, a state directory holding a copy of the queue. The run of
2026-12-22 used scratchpad/state and measured HEAD a83f0a4. Status has been slimmer since 33447d0
(schema 2), so today's code gives other sizes.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from compute_runner.client import Client
from compute_runner.models import Config

c = Client(config=Config(state_dir=Path(sys.argv[1])))
r = c.agent().status(limit=100)


def J(v):
    return len(json.dumps(v, ensure_ascii=False, separators=(",", ":")))


base = J(r)
jobs = r["jobs"]


def drop(keys):
    return J(dict(r, jobs=[{k: v for k, v in j.items() if k not in keys} for j in jobs]))


print("status limit=100 bytes", base, "~tokens", base // 4)
for keys in (
    ["params"],
    ["outputs_ready"],
    ["batch_id", "batch_index"],
    ["run_dir"],
    ["url"],
    ["internet", "resource"],
    ["params", "outputs_ready", "batch_id", "batch_index", "internet"],
):
    print("without", keys, "saves", base - drop(keys), f"({(base - drop(keys)) / base:.0%})")
# params identical across jobs of the same experiment?
by = defaultdict(list)
for j in jobs:
    by[j["name"]].append(j.get("params", {}))
same = 0
tot = 0
for ps in by.values():
    if len(ps) < 2:
        continue
    keys = set().union(*ps)
    const = [k for k in keys if len({json.dumps(p.get(k)) for p in ps}) == 1]
    same += len(const)
    tot += len(keys)
print("param keys constant within an experiment (on this page):", same, "of", tot)

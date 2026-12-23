"""Hard-link double count in cleanup (docs/measurements.md, "Data audit").

Usage: python hl.py STATE_DIR, a state directory that does not exist yet. The run of 2026-12-22
used scratchpad/s2. It measured HEAD a83f0a4.
"""

import os
import sys
import time
from pathlib import Path

from compute_runner.cleanup import Cleanup
from compute_runner.client import Client
from compute_runner.models import Config

S = Path(sys.argv[1])
D = "ab" * 32
(S / "bundles" / D).mkdir(parents=True)
(S / "uploads" / D / "dataset").mkdir(parents=True)
(S / "bundles" / D / "payload.zip").write_bytes(os.urandom(1 << 20))
os.link(S / "bundles" / D / "payload.zip", S / "uploads" / D / "dataset" / "payload.zip")
time.sleep(0.05)
c = Client(config=Config(state_dir=S))
cl = Cleanup(c, older_than_days=0, accounts=[])
rep = cl.report(cl.items())
print("reported reclaimable", rep["totals"]["reclaimable"], "actual disk bytes", 1 << 20)

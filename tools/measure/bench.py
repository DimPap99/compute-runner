"""Re-snapshot of unchanged data (docs/measurements.md, "Data audit").

Usage: python bench.py DATA_FOLDER BUNDLES_FOLDER. DATA_FOLDER is an existing empty folder the
script fills with 10 files of 20 MiB; BUNDLES_FOLDER receives the bundle. The run of 2026-12-22
used bench/data and bench/state/bundles in the scratch folder. It measured HEAD a83f0a4.
"""

import hashlib
import os
import sys
import time
from pathlib import Path

from compute_runner.bundle import snapshot_bundle

root = Path(sys.argv[1])
bundles = Path(sys.argv[2])
rng = os.urandom
for i in range(10):
    p = root / f"f{i}.bin"
    with p.open("wb") as f:
        for _ in range(20):  # 20 x 1 MiB
            f.write(rng(200 * 1024))
            f.write(b"0123456789abcdef" * (824 * 1024 // 16))
files = sorted(x.name for x in root.iterdir())
total = sum((root / x).stat().st_size for x in files)
for run in (1, 2):
    a = time.perf_counter()
    r = snapshot_bundle(root, files, bundles)
    b = time.perf_counter()
    print(f"snapshot run {run}: {b - a:.2f} s for {total / 2**20:.0f} MiB, digest {r['digest'][:12]}")
a = time.perf_counter()
for x in files:
    h = hashlib.sha256()
    with (root / x).open("rb") as f:
        while c := f.read(1 << 20):
            h.update(c)
print(f"sha256 only: {time.perf_counter() - a:.2f} s")
a = time.perf_counter()
for x in files:
    os.stat(root / x)
print(f"stat only: {(time.perf_counter() - a) * 1000:.2f} ms")
z = bundles / r["digest"] / "payload.zip"
print("zip bytes", z.stat().st_size)

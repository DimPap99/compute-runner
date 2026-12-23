"""Secret screen share (docs/measurements.md, "Data audit"). Usage: python bench2.py

It measured HEAD a83f0a4.
"""

import os
import time
import zlib

from compute_runner.security import detected_secret

chunk = b"".join(os.urandom(200 * 1024) + b"0123456789abcdef" * (824 * 1024 // 16) for _ in range(1))
N = 200
a = time.perf_counter()
for _ in range(N):
    detected_secret(chunk)
print(f"secret screen 200 MiB: {time.perf_counter() - a:.2f} s")
a = time.perf_counter()
for _ in range(N):
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    c.compress(chunk)
    c.flush()
print(f"deflate level 6 200 MiB: {time.perf_counter() - a:.2f} s")

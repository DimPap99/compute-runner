"""Slowest secret patterns (docs/measurements.md, "Data audit"). Usage: python bench3.py

It measured HEAD a83f0a4.
"""

import os
import time

from compute_runner.security import _SECRET_PATTERNS

chunk = os.urandom(200 * 1024) + b"0123456789abcdef" * (824 * 1024 // 16)
text = (b"epoch 1 loss=0.1234 acc=0.9 lr=0.003\n" * 30000)[: 1 << 20]
for label, data in (("binary-ish 1MiB", chunk), ("text 1MiB", text)):
    res = []
    for kind, p in _SECRET_PATTERNS:
        a = time.perf_counter()
        for _ in range(5):
            p.search(data)
        res.append(((time.perf_counter() - a) / 5 * 1000, kind))
    res.sort(reverse=True)
    print(label, [(round(t, 1), k) for t, k in res[:5]], "sum ms", round(sum(t for t, _ in res), 1))

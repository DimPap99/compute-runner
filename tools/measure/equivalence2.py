"""Targeted equivalence samples (docs/measurements.md).

Usage: python equivalence2.py OLD_SECURITY NEW_SECURITY, as for equivalence.py, whose module this imports.
The run of 2026-12-22 compared the same two files as equivalence.py.
"""

import random

from equivalence import compare, old  # runs the first fuzz on import is too slow; guard below

rng = random.Random(11)
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def run(n, chars):
    return "".join(rng.choice(chars) for _ in range(n))


EDGE = ["", " ", "a", "Z", "0", "_", "-", ".", "\n", "="]
count = 0
for _ in range(200_000):
    pre, post = rng.choice(EDGE), rng.choice(EDGE)
    which = rng.randrange(3)
    if which == 0:
        body = "eyJ" + ".".join(
            run(rng.choice([9, 10, 11, 25]), ALNUM + "_-") for _ in range(rng.choice([2, 3, 4]))
        )
    elif which == 1:
        body = rng.choice(["AKIA", "ASIA", "AKIa", "AIIA"]) + run(
            rng.choice([15, 16, 17]), "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
    else:
        body = (
            rng.choice(["KAGGLE_KEY", "kaggle_key", "Kaggle-Key", "KAGGLEKEY"])
            + rng.choice(["=", ":", " = ", ": ", "\t=\t", "=="])
            + rng.choice(["", "'", '"'])
            + run(rng.choice([31, 32, 33]), "0123456789abcdefABCDEFg")
        )
    data = (pre + body + post).encode()
    compare(data, data)
    count += any(p.search(data) for _, p in old._SECRET_PATTERNS)
print("targeted JWT/AWS/KAGGLE_KEY samples: 200000, detected by originals:", count)

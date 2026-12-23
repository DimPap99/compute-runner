"""Throughput of detected_secret on 20 MiB: 10 MiB synthetic text, 10 MiB random bytes.

Screens in 1 MiB chunks with the previous chunk's 512-byte tail, as bundle._stream does.
Usage: python bench_screen.py MODULE_PATH [MODULE_PATH ...]; best of 3 per module. The run of
2026-12-22 measured security_before.py (HEAD a83f0a4) and the phase 1 security.py (first committed
in e917596).
"""

import importlib.util
import random
import sys
import time

MIB = 1024 * 1024
SEED = 13


def text(size: int, rng: random.Random) -> bytes:
    words = (
        "def class return import numpy as np torch model loss epoch batch for in range if else "
        "password token secret api_key access_token key value config path data train test "
        "sk- eyJ AKIA KGAT ghp_ glpat xoxb- AIza sk_live_ rk_live_ BEGIN CERTIFICATE format "
        "print(f'{loss:.4f}') = : == 0.001 42 3.14159 None True False self.w.append(x)"
    ).split()
    near = [
        "password = os.environ['PW']",
        "api_key: str = ''",
        "secret_key=None",
        "token = get_token()",
        "-----BEGIN CERTIFICATE-----",
        '"format": "csv"',
        "KAGGLE_KEY=<set me>",
        "eyJshort.eyJ.x",
        "sk-short",
    ]
    out, total = [], 0
    while total < size:
        if rng.random() < 0.05:
            line = rng.choice(near)
        else:
            line = " ".join(rng.choice(words) for _ in range(rng.randint(3, 14)))
        encoded = (line + "\n").encode()
        out.append(encoded)
        total += len(encoded)
    return b"".join(out)[:size]


def corpus() -> bytes:
    rng = random.Random(SEED)
    return text(10 * MIB, rng) + rng.randbytes(10 * MIB)


def screen(detected_secret, data: bytes) -> list:
    found, tail = [], b""
    for start in range(0, len(data), MIB):
        chunk = data[start : start + MIB]
        if kind := detected_secret(tail + chunk):
            found.append((start, kind))
        tail = chunk[-512:]
    return found


def load(path: str):
    spec = importlib.util.spec_from_file_location("screen_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.detected_secret


def main():
    data = corpus()
    halves = {"all 20 MiB": data, "text 10 MiB": data[: 10 * MIB], "random 10 MiB": data[10 * MIB :]}
    for path in sys.argv[1:]:
        detected_secret = load(path)
        print(path)
        for label, part in halves.items():
            best = None
            for _ in range(3):
                started = time.perf_counter()
                found = screen(detected_secret, part)
                elapsed = time.perf_counter() - started
                best = elapsed if best is None else min(best, elapsed)
            mib = len(part) / MIB
            print(
                f"  {label}: best {best:.3f} s, {1000 * best / mib:.1f} ms/MiB, {mib / best:.1f} MiB/s, "
                f"found={found}"
            )


if __name__ == "__main__":
    main()

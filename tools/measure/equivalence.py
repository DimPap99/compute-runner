"""One-off: the rewritten per-kind patterns and the combined screen against the original patterns.

Usage: python equivalence.py OLD_SECURITY NEW_SECURITY: the paths of security.py before (security_before.py)
and after. The run of 2026-12-22 compared security_before.py (HEAD a83f0a4) with the phase 1
src/compute_runner/security.py (first committed in e917596).
equivalence2.py imports this module and takes the same arguments.
"""

import importlib.util
import random
import sys

from bench_screen import corpus


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old = load("old", sys.argv[1])
new = load("new", sys.argv[2])
assert [k for k, _ in old._SECRET_PATTERNS] == [k for k, _ in new._SECRET_PATTERNS]

FRAGMENTS = [
    b"KGAT_",
    b"kgat_",
    b"KgAt_",
    b"AKIA",
    b"ASIA",
    b"akia",
    b"gh",
    b"ghp_",
    b"gho_",
    b"ghx_",
    b"glpat-",
    b"GLPAT-",
    b"sk-",
    b"sk-proj-",
    b"SK-",
    b"AIza",
    b"aiza",
    b"xoxb-",
    b"xoxz-",
    b"sk_live_",
    b"rk_live_",
    b"Sk_live_",
    b"eyJ",
    b".",
    b"KAGGLE_KEY",
    b"kaggle-key",
    b"Kaggle_Key",
    b"=",
    b":",
    b" ",
    b"\t",
    b"\n",
    b"'",
    b'"',
    b"password",
    b"PASSWD",
    b"Password",
    b"api_key",
    b"API-KEY",
    b"apikey",
    b"access_token",
    b"Access-Token",
    b"auth_token",
    b"client_secret",
    b"CLIENT-SECRET",
    b"private_key",
    b"PrivateKey",
    b"secret_key",
    b"Secret-Key",
    b"secretkey",
    b"-----BEGIN PRIVATE KEY-----",
    b"-----BEGIN RSA PRIVATE KEY-----",
    b"-----BEGIN CERTIFICATE-----",
    b"-----END RSA PRIVATE KEY-----",
    b'"format": "compute-runner-accounts"',
    b'"format":"csv"',
    b"x",
    b"A",
    b"a",
    b"0",
    b"_",
    b"-",
    b"/",
    b"+",
    b"~",
    b"[redacted]",
    b"\xff",
    b"\x00",
    b"\xc3\xa9",
]
ALNUM = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
HEX = b"0123456789abcdefABCDEF"


def sample(rng):
    parts = []
    for _ in range(rng.randint(1, 8)):
        r = rng.random()
        if r < 0.55:
            parts.append(rng.choice(FRAGMENTS))
        elif r < 0.8:
            parts.append(
                bytes(
                    rng.choice(ALNUM)
                    for _ in range(rng.choice([1, 2, 9, 10, 11, 12, 15, 16, 17, 19, 20, 21, 29, 30, 31, 40]))
                )
            )
        else:
            parts.append(bytes(rng.choice(HEX) for _ in range(rng.choice([31, 32, 33, 40]))))
    return b"".join(parts)


def compare(data, label):
    assert (old.detected_secret(data) is None) == (new.detected_secret(data) is None), (label, data)
    kind = new.detected_secret(data)
    if kind is not None:
        assert dict(new._SECRET_PATTERNS)[kind].search(data), (label, data)
    for (kind, before), (_, after) in zip(old._SECRET_PATTERNS, new._SECRET_PATTERNS, strict=True):
        spans_before = [m.span() for m in before.finditer(data)]
        spans_after = [m.span() for m in after.finditer(data)]
        assert spans_before == spans_after, (label, kind, data, spans_before, spans_after)
    try:
        text = data.decode("utf-8", "surrogateescape")
    except Exception:
        return
    for strict in (False, True):
        assert old.redact_secrets(text, strict=strict) == new.redact_secrets(text, strict=strict), (
            label,
            data,
        )


if __name__ == "__main__":
    rng = random.Random(7)
    hits = {k: 0 for k, _ in old._SECRET_PATTERNS}
    N = 300_000
    for i in range(N):
        data = sample(rng)
        compare(data, i)
        for k, p in old._SECRET_PATTERNS:
            if p.search(data):
                hits[k] += 1
    print("fuzz samples:", N, "hits per kind (original patterns):", hits)
    data = corpus()
    for start in range(0, len(data), 1 << 20):
        compare(data[start : start + (1 << 20)], f"corpus@{start}")
    print("20 MiB corpus: same spans per kind and same detection")

"""The secret screen: one combined pattern that finds what each kind's pattern finds (D-13)."""

import random
import re

from compute_runner import security
from compute_runner.security import detected_secret

# Each kind's pattern before D-13 rewrote them for one pass: the reference the screen must keep to.
ORIGINAL = {
    kind: re.compile(pattern)
    for kind, pattern in (
        (
            "private key",
            rb"-----BEGIN (?:ENCRYPTED |RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
            rb"(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?",
        ),
        ("account export", rb'"format"\s*:\s*"compute-runner-accounts"'),
        ("Kaggle token", rb"(?i)(?<![A-Za-z0-9])KGAT_[A-Za-z0-9._~+/=-]{12,}"),
        ("Kaggle API key", rb"(?i)KAGGLE_KEY\s*[:=]\s*['\"]?[0-9a-f]{32}"),
        ("AWS access key", rb"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])"),
        ("GitHub token", rb"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"),
        ("GitLab token", rb"(?<![A-Za-z0-9])glpat-[A-Za-z0-9_-]{20,}"),
        ("OpenAI key", rb"(?<![A-Za-z0-9])sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
        ("Google API key", rb"(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{30,}"),
        ("Slack token", rb"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{20,}"),
        ("Stripe live key", rb"(?<![A-Za-z0-9])(?:sk|rk)_live_[A-Za-z0-9]{16,}"),
        (
            "JSON web token",
            rb"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])",
        ),
        (
            "assigned credential",
            rb"(?ix)(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
            rb"private[_-]?key|password|passwd|secret[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_./+~=-]{16,}",
        ),
    )
}
# The samples of the other tests, one of each kind, two kinds together, and near misses.
CORPUS = [
    "KAGGLE_KEY=" + "a" * 32,
    "KGAT_" + "a" * 24,
    "KGAT_typed_token",
    "kgat_" + "Ab9." * 4,
    "kaggle_key = '" + "ABCDEF0123456789" * 2 + "'",
    "-----BEGIN PRIVATE KEY-----\nMIIsecretbody\n-----END PRIVATE KEY-----",
    "-----BEGIN OPENSSH PRIVATE KEY-----\r\nb3BlbnNzaC1rZXktdjE=\r\n-----END OPENSSH PRIVATE KEY-----\r\n",
    '{"format": "compute-runner-accounts", "accounts": []}',
    "failed https://name:password@example.test/file?signature=value KAGGLE_KEY=" + "a" * 32,
    "Running basic sanity checks; num_tokens=524288",
    "aws_key = AKIAIOSFODNN7EXAMPLE",
    "ghp_" + "A1b2" * 9,
    "glpat-" + "x_y-" * 5,
    "sk-proj-" + "a" * 24,
    "AIza" + "B" * 35,
    "xoxb-1234-5678-" + "abcd" * 4,
    "rk_live_" + "Z" * 16,
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "Client-Secret: 'correct-horse-battery-staple'",
    "SECRETKEY=" + "q" * 16,
    "ghp_" + "a" * 20 + " KGAT_" + "b" * 12,
    "password=" + "x" * 12 + "KAGGLE_KEY: '" + "F" * 32 + "'",
    "KGAT_" + "a" * 11,
    "KAGGLE_KEY=" + "a" * 31,
    "kaggle-key: " + "a" * 32,
    "AKIA" + "B" * 15,
    "AKIA" + "B" * 17,
    "ghx_" + "a" * 36,
    "task-" + "a" * 20,
    "disk_live_" + "a" * 16,
    "AIza" + "a" * 29,
    "xoxz-" + "a" * 20,
    "eyJ" + "a" * 9 + ".bbbbbbbbbb.cccccccccc",
    "password = short",
    "passwords = " + "a" * 16,
    "token = get_token()",
    "-----BEGIN CERTIFICATE-----",
    '"format": "csv"',
    "Café naïve",
]
# What may surround a sample, so that the checks of what precedes and follows a credential are tried.
CONTEXTS = [
    (b"", b""),
    (b" ", b"\n"),
    (b"x", b"x"),
    (b"0", b"Z"),
    (b"_", b"-"),
    (b"=", b"."),
    (b"\x00\xff", b"\xfe"),
]


def samples():
    yield random.Random(13).randbytes(1 << 16)
    for text in CORPUS:
        for before, after in CONTEXTS:
            yield before + text.encode() + after


def first_kind(data: bytes) -> str | None:
    """The kind whose original pattern matches first in data; on a tie, the earlier kind."""
    found = [
        (match.start(), index)
        for index, pattern in enumerate(ORIGINAL.values())
        if (match := pattern.search(data))
    ]
    return list(ORIGINAL)[min(found)[1]] if found else None


def spans(pattern, data: bytes) -> list:
    return [match.span() for match in pattern.finditer(data)]


def test_d13_the_combined_screen_detects_what_each_pattern_detects():
    seen = set()
    for data in samples():
        seen.add(first_kind(data))
        assert detected_secret(data) == first_kind(data), data
    # Every kind was found, and data with none of them was screened too.
    assert seen == {*ORIGINAL, None}


def test_d13_each_kind_matches_where_its_original_pattern_did():
    # Redaction replaces each kind's matches in turn, so it removes exactly what it removed before.
    patterns = dict(security._SECRET_PATTERNS)
    assert list(patterns) == list(ORIGINAL)
    for data in samples():
        for kind, original in ORIGINAL.items():
            assert spans(patterns[kind], data) == spans(original, data), (kind, data)

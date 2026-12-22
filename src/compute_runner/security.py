"""Credential screening and redaction shared by local and remote artifacts."""

from __future__ import annotations

import hashlib
import re

SECRET_FILE_NAMES = {
    ".env",
    ".envrc",
    ".git-credentials",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "access_token",
    "application_default_credentials.json",
    "auth.json",
    "credentials",
    "credentials.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "kaggle.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "service-account.json",
}
SECRET_SUFFIXES = {".jks", ".key", ".keystore", ".p12", ".pem", ".pfx", ".tfstate"}
# The format field of an account export (see account_export), which never enters a bundle either.
ACCOUNT_EXPORT_FORMAT = "compute-runner-accounts"

_SECRET_ENV_NAME = re.compile(
    r"(?:^|[_-])(?:API[_-]KEY|AUTH|CREDENTIALS?|KEY|PASSWORD|PASSWD|PRIVATE[_-]KEY|SECRET|TOKEN)(?:$|[_-])"
)
_REDACT_FIELD = re.compile(
    r"(['\"]?[A-Z0-9_-]{0,64}(?:KAGGLE[_-]?KEY|API[_-]?KEY|TOKEN|SECRET|PASSWORD|PASSWD|"
    r"PRIVATE[_-]?KEY|CREDENTIALS?)[A-Z0-9_-]{0,64}['\"]?\s*[:=]\s*['\"]?)[^'\"\s,;}\]]+",
    re.I,
)
# Each kind's pattern starts with a plain character or character class and checks what precedes that
# character only after it, as in g(?<![A-Za-z0-9]g)h for a "gh" that no letter or digit precedes. The
# combined screen below then skips a kind at once wherever its first character is absent, which makes
# one pass about four times faster than one pass per kind (D-13). Flags stay scoped, as in (?i:...),
# and no pattern holds a numbered group, so that they join into one pattern.
_SECRET_PATTERNS = (
    (
        "private key",
        re.compile(
            rb"-----BEGIN (?:ENCRYPTED |RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
            rb"(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?"
        ),
    ),
    ("account export", re.compile(rb'"format"\s*:\s*"' + ACCOUNT_EXPORT_FORMAT.encode() + rb'"')),
    ("Kaggle token", re.compile(rb"[Kk](?<![A-Za-z0-9][Kk])(?i:GAT_[A-Za-z0-9._~+/=-]{12,})")),
    ("Kaggle API key", re.compile(rb"[Kk](?i:AGGLE_KEY\s*[:=]\s*['\"]?[0-9a-f]{32})")),
    ("AWS access key", re.compile(rb"A(?<![A-Z0-9]A)(?:KIA|SIA)[A-Z0-9]{16}(?![A-Z0-9])")),
    ("GitHub token", re.compile(rb"g(?<![A-Za-z0-9]g)h[pousr]_[A-Za-z0-9]{20,}")),
    ("GitLab token", re.compile(rb"g(?<![A-Za-z0-9]g)lpat-[A-Za-z0-9_-]{20,}")),
    ("OpenAI key", re.compile(rb"s(?<![A-Za-z0-9]s)k-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("Google API key", re.compile(rb"A(?<![A-Za-z0-9]A)Iza[A-Za-z0-9_-]{30,}")),
    ("Slack token", re.compile(rb"x(?<![A-Za-z0-9]x)ox[baprs]-[A-Za-z0-9-]{20,}")),
    ("Stripe live key", re.compile(rb"[rs](?<![A-Za-z0-9][rs])k_live_[A-Za-z0-9]{16,}")),
    (
        "JSON web token",
        re.compile(
            rb"e(?<![A-Za-z0-9_-]e)yJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
            rb"\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])"
        ),
    ),
    (
        # api_key, access_token, auth_token, client_secret, private_key, password, passwd and
        # secret_key, by first letter, given a value.
        "assigned credential",
        re.compile(
            rb"[AaCcPpSs](?i:(?<=a)(?:pi[_-]?key|ccess[_-]?token|uth[_-]?token)|(?<=c)lient[_-]?secret|"
            rb"(?<=p)(?:rivate[_-]?key|assword|asswd)|(?<=s)ecret[_-]?key)"
            rb"\s*[:=]\s*['\"]?[A-Za-z0-9_./+~=-]{16,}"
        ),
    ),
)
# One pass for all kinds. Each alternative ends in an empty group that names its kind: a group
# around the alternative would hide its first character from the skip.
_SECRET_SCREEN = re.compile(
    b"|".join(
        b"%s(?P<kind%d>)" % (pattern.pattern, index) for index, (_, pattern) in enumerate(_SECRET_PATTERNS)
    )
)
_SCREEN_KINDS = {f"kind{index}": kind for index, (kind, _) in enumerate(_SECRET_PATTERNS)}
# Saved beside every screened bundle (see bundle.BundleWriter): changed patterns screen it again.
SCREEN_VERSION = hashlib.sha256(_SECRET_SCREEN.pattern).hexdigest()[:16]


def secret_filename(name: str) -> bool:
    """Return whether a basename should never enter a source or input bundle."""
    folded = name.casefold()
    return (
        folded in SECRET_FILE_NAMES
        or folded.startswith(".env.")
        or folded.startswith(("id_dsa_", "id_ecdsa_", "id_ed25519_", "id_rsa_"))
        or any(folded.endswith(suffix) for suffix in SECRET_SUFFIXES)
        or folded.endswith(".tfstate.backup")
    )


def detected_secret(data: bytes | str) -> str | None:
    """Identify high-confidence credential material without returning the value.

    Data holding several kinds reports the kind found first in it.
    """
    raw = data.encode() if isinstance(data, str) else data
    found = _SECRET_SCREEN.search(raw)
    return _SCREEN_KINDS[found.lastgroup] if found else None


def validate_nonsecret_env(env: dict[str, str], *, label="env variable") -> None:
    """env and parameters are persisted and uploaded, so reject values that look secret."""
    for name, value in env.items():
        if _SECRET_ENV_NAME.search(name.upper()):
            raise ValueError(f"{label} {name} looks secret; only nonsecret values are accepted")
        if kind := detected_secret(value):
            raise ValueError(f"{label} {name} contains a detected {kind}; do not submit credentials")


def redacted_env_record(value: dict) -> dict:
    """Copy a dumped job record while hiding environment values in user-facing artifacts."""
    value = dict(value)
    spec = dict(value.get("spec", {}))
    if "env" in spec:
        spec["env"] = {name: "[redacted]" for name in spec["env"]}
    value["spec"] = spec
    return value


def redact_secrets(value, *, strict=False) -> str:
    """Remove credentials from text before persistence or display.

    URL passwords and known credential formats are always removed. strict also removes
    anything credential-shaped (URL query strings, words after Bearer/Basic, values of
    token/key/secret/password fields), which can hide ordinary text such as num_tokens=512.
    """
    text = re.sub(r"(https?://)[^\s/@:]+:[^\s/@]+@", r"\1[redacted]@", str(value), flags=re.I)
    raw = text.encode("utf-8", "surrogatepass")
    for _, pattern in _SECRET_PATTERNS:
        raw = pattern.sub(b"[redacted]", raw)
    text = raw.decode("utf-8", "surrogatepass")
    if strict:
        text = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", text, flags=re.I)
        text = re.sub(r"(?i)(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]+", "[redacted]", text)
        if any(
            marker in text.casefold()
            for marker in ("key", "token", "secret", "password", "passwd", "credential")
        ):
            text = _REDACT_FIELD.sub(r"\1[redacted]", text)
    return text

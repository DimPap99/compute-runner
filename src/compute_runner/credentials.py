"""The credentials file: every account's secrets in one place, beside the configuration.

    {
      "kaggle:alice": {"username": "alice", "key": "..."},
      "kaggle:bob": {"token": "KGAT_..."},
      "ssh:lab": {"key": "~/.ssh/id_ed25519", "passphrase": "..."},
      "ssh:lab-cpu": {"password": "..."}
    }

account add writes it, and the user may edit it. It is read only on this machine, to log in:
nothing in it is uploaded, stored with jobs, logged, or shown in responses.
"""

from __future__ import annotations

import json
from pathlib import Path

from .files import atomic_json, file_lock
from .models import Account
from .paths import config_path
from .providers import ADAPTERS, adapter


def credentials_path() -> Path:
    return config_path().parent / "credentials.json"


def _load() -> dict:
    path = credentials_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except ValueError as error:  # The message gives a position, never the file's contents.
        raise ValueError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} must map account IDs to their credentials")
    return data


def account_secrets(account_id: str) -> dict:
    """The saved secrets of one account, or {} when it has none (the provider's defaults apply)."""
    found = {key.casefold(): value for key, value in _load().items()}.get(account_id.casefold(), {})
    provider = account_id.split(":", 1)[0].casefold()
    fields = adapter(provider).secret_fields if provider in ADAPTERS else frozenset()
    unknown = set(found) - fields if isinstance(found, dict) else None
    if unknown is None or unknown or not all(isinstance(value, str) for value in found.values()):
        allowed = ", ".join(sorted(fields))
        raise ValueError(f"Credentials of {account_id} in {credentials_path()} take text fields: {allowed}")
    return found


def imported_key_path(account_id: str) -> Path:
    """Where account import keeps an SSH account's private key: beside the credentials file."""
    return credentials_path().parent / "keys" / account_id.casefold().replace(":", "-")


def save_secrets(account_id: str, secrets: dict | None) -> Path:
    """Replace one account's secrets; None forgets them. The file is readable by this user only.

    The file is read, changed and written under its lock, so concurrent commands keep each other's
    accounts. A key that account import saved for the account is deleted once its secrets no longer
    name it.
    """
    path = credentials_path()
    with file_lock(path):
        saved = _load()
        data = {key: value for key, value in saved.items() if key.casefold() != account_id.casefold()}
        if secrets:
            data[account_id] = secrets
        if data != saved:
            atomic_json(path, data)
    imported = imported_key_path(account_id)
    if (secrets or {}).get("key") != str(imported):
        imported.unlink(missing_ok=True)
    return path


def login_source(account: Account) -> tuple[str, dict | Path | None]:
    """Where an account's login comes from, the first found: ("saved", its credentials file entry),
    else a file an older configuration names, ("credentials", Kaggle's credentials file),
    ("password", an SSH password file) or ("key", an SSH key); else ("default", None), the
    provider's own discovery."""
    if secrets := account_secrets(account.id):
        return "saved", secrets
    ssh = account.ssh
    named = [
        ("credentials", account.credentials),
        ("password", ssh and ssh.password_file),
        ("key", ssh and ssh.key),
    ]
    return next(((kind, path) for kind, path in named if path is not None), ("default", None))


def login_secrets(account: Account) -> dict:
    """The secrets an account logs in with, from where login_source says; {} when the provider's
    defaults apply."""
    kind, found = login_source(account)
    if kind == "credentials":
        return kaggle_secrets(found.expanduser().read_text())
    if kind == "password":
        return {"password": found.expanduser().read_text().rstrip("\n")}
    if kind == "key":
        return {"key": str(found)}
    return found if kind == "saved" else {}


def kaggle_secrets(text: str) -> dict:
    """Secrets from a kaggle.json (username and key) or an access token."""
    text = text.strip()
    try:
        values = json.loads(text)
    except ValueError:
        values = None
    if isinstance(values, dict):
        return {name: str(values[name]) for name in ("username", "key") if name in values}
    return {"token": text}

"""What every command module shares: the invocation's client and output, and saving settings."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from ..client import Client
from ..files import atomic_json, file_lock
from ..models import Config, checked_states
from ..paths import config_path
from .output import Output


def client(ctx: typer.Context) -> Client:
    return ctx.obj["client"]


def output(ctx: typer.Context) -> Output:
    return ctx.obj["output"]


def full_id(ctx: typer.Context, value: str) -> str:
    """A complete job ID from an unambiguous prefix."""
    return client(ctx).store.resolve_id(value)


def selected(ctx: typer.Context, values, *, batch=None, account=None, states=None) -> list[str]:
    """The selected jobs: named ones (prefixes allowed), a batch's, or an account's, in some states.

    Exactly one of values, batch and account selects.
    """
    if sum(bool(item) for item in (values, batch, account)) != 1:
        raise ValueError("Select jobs by ID, --batch or --account")
    store = client(ctx).store
    named = store.resolve_ids(list(values)) if values else None
    account = account and client(ctx).config.account(account).id
    states = checked_states(states or None)
    _, jobs = store.page(job_ids=named, batch_id=batch, account=account, states=states, limit=-1)
    return [job.id for job in jobs]


def save_settings(ctx: typer.Context, *, unset=(), **changes) -> Config:
    """Validate and save the settings a command changes; the file keeps the others as it holds them.

    The file holds only settings someone set, so a changed default reaches existing users; unset
    names settings removed from it, so their defaults apply again. A change may be a function of
    the saved settings (a Config). The file is read, changed and written under its lock, so a
    change computed that way keeps another command's concurrent change.
    """
    changes = {key: value for key, value in changes.items() if value is not None}
    path = config_path()
    with file_lock(path):
        # The saved file, not this invocation's configuration: a one-off --state-dir must not persist.
        saved = {key: value for key, value in _saved_settings(path).items() if key not in unset}
        current = Config.model_validate(saved)
        changes = {key: value(current) if callable(value) else value for key, value in changes.items()}
        config = Config.model_validate(saved | changes)
        atomic_json(path, saved | config.model_dump(mode="json", include=set(changes)), if_changed=True)
    if client(ctx).worker_health()["running"]:
        # The worker reads configuration when it starts; stderr keeps --json output parseable.
        typer.echo("Restart the worker to apply this change: compute-runner service restart", err=True)
    return config


def _saved_settings(path: Path) -> dict:
    """The settings the file holds, with those of older versions in their current form."""
    saved = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(saved, dict):
        raise ValueError(f"{path} must hold a JSON object of settings")
    return Config.upgrade(saved)

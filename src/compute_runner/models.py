"""Public workload and durable state models. No authentication on import."""

from __future__ import annotations

import math
import re
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Literal, get_args

from pydantic import BaseModel, ByteSize, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .paths import application_dir, config_path
from .security import validate_nonsecret_env

# Validation context of records read back from the state directory; see Model.
SAVED = {"saved": True}


class Model(BaseModel):
    """Strict for what people write: an unknown key is a mistake to report.

    Records the runner saved itself are read with context SAVED, which drops keys this version
    does not know: fields retired since, or added by a newer version.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _known_keys(cls, data, info: ValidationInfo):
        if isinstance(data, dict) and info.context and info.context.get("saved"):
            return {key: value for key, value in data.items() if key in cls.model_fields}
        return data

    @classmethod
    def load(cls, text: str | bytes):
        """A record this runner saved as JSON."""
        return cls.model_validate_json(text, context=SAVED)


# Each provider has an adapter (providers.ADAPTERS).
ProviderName = Literal["kaggle", "ssh"]
PROVIDERS = get_args(ProviderName)
Pool = Literal["cpu", "gpu"]
# An input value naming data that is not a local path: another job's outputs, or a provider dataset.
_REFERENCE = re.compile(rf"^(job|{'|'.join(PROVIDERS)}):(.+)$")


# A path on one SSH machine: NAME:/PATH, or /PATH on the job's own machine until submission names it.
SSH_PATH = re.compile(r"^(?:(?P<machine>[A-Za-z0-9_-]+):)?(?P<path>/.*)$")


def input_reference(value) -> tuple[str, str] | None:
    """("job", "ID[/PATH]") or (provider, dataset reference); None for a local path.

    An ssh reference is an absolute path, optionally after its machine's name; the others are
    never absolute.
    """
    match = _REFERENCE.match(str(value))
    if not match:
        return None
    kind, rest = match.groups()
    if (SSH_PATH.match(rest) is None) if kind == "ssh" else rest.startswith("/"):
        return None
    return kind, rest


class JobSpec(Model):
    source: Path
    name: str = "workload"
    entrypoint: str | None = None
    module: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    gpu: bool = False
    accelerator: str | None = None
    internet: bool = False
    timeout_seconds: int = Field(default=43200, ge=1)
    datasets: list[str] = Field(default_factory=list)
    inputs: dict[str, Path] = Field(default_factory=dict)
    requirements: str | None = None
    exclude: list[str] = Field(default_factory=list)
    auto_download: bool = True
    output_patterns: list[str] | None = None
    # Passed to the workload as --NAME VALUE and KGR_PARAMS_JSON, and shown with its results.
    params: dict[str, str | int | float | bool] = Field(default_factory=dict)
    # Parent of the experiment folders; None uses the configured folder or results/ beside the code.
    results_dir: Path | None = None
    # Caps on the run's memory (bytes, or a size such as "8GiB") and CPU cores, where the machine
    # enforces them: SSH machines whose user manager lingers (docs/ssh.md, "Limits"). None takes
    # the account's default, if it has one.
    memory_limit: ByteSize | None = Field(default=None, gt=0)
    core_limit: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_options(self):
        if self.accelerator:
            self.gpu = True
        if self.requirements and not self.internet:
            raise ValueError("requirements installation requires internet=True")
        self._check_command()
        self._check_names()
        self._check_params()
        validate_nonsecret_env(self.env)
        # Parameters are shown in results folders and on the command line.
        validate_nonsecret_env({name: str(value) for name, value in self.params.items()}, label="parameter")
        return self

    def _check_command(self):
        if self.entrypoint and self.module:
            raise ValueError("Choose entrypoint or module, not both")
        if self.module and not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", self.module):
            raise ValueError("module must be a Python dotted module name")

    def _check_names(self):
        for name in [*self.env, *self.inputs]:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"Invalid environment/input name: {name}")
        if len({name.upper() for name in self.inputs}) != len(self.inputs):
            raise ValueError("Input names must be unique ignoring case")
        if any(key.startswith("KGR_") for key in self.env):
            raise ValueError("KGR_ environment variables are reserved")

    def _check_params(self):
        for name, value in self.params.items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
                raise ValueError(f"Invalid parameter name: {name}")
            # Records are saved as JSON, which would store infinity or NaN as null and never load again.
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Parameter {name} must be a finite number")

    @property
    def pool(self) -> Pool:
        """The slots a run of this spec takes on its account."""
        return "gpu" if self.gpu else "cpu"

    def command_args(self) -> list[str]:
        """args, then each parameter as --NAME VALUE; true passes --NAME alone and false omits it."""
        result = list(self.args)
        for name, value in self.params.items():
            if value is True:
                result.append(f"--{name}")
            elif value is not False:
                result += [f"--{name}", str(value)]
        return result

    def dataset_inputs(self) -> dict[str, tuple[str, str]]:
        """Inputs that name a provider dataset: {alias: (provider, reference)}."""
        found = {alias: input_reference(value) for alias, value in self.inputs.items()}
        return {alias: ref for alias, ref in found.items() if ref and ref[0] != "job"}


# USER@HOST[:PORT] of a jump host; a port up to five digits, checked by the connection.
JUMP = re.compile(r"^(?P<user>[^@\s:/]+)@(?P<host>[^@\s:/]+)(?::(?P<port>\d{1,5}))?$")


class SshSettings(Model):
    """How to reach one machine over SSH. Its key or password is in the credentials file."""

    host: str = Field(min_length=1)
    port: int = Field(default=22, ge=1, le=65535)
    username: str = Field(min_length=1)
    # Older configurations named a key or password file here; account add now keeps both in the
    # credentials file (see credentials.py), which takes precedence.
    key: Path | None = None
    password_file: Path | None = None
    # Where runs, bundles and virtual environments live on the machine; relative to the home folder.
    workdir: str = ".compute-runner"
    python: str = "python3"
    # Run each job in a systemd scope of its own when the machine's user manager lingers: exact
    # resource figures, and the only way limits apply (docs/ssh.md, "Limits").
    scope: bool = True
    # Limits for jobs that set none themselves; see JobSpec.
    memory_limit: ByteSize | None = Field(default=None, gt=0)
    core_limit: float | None = Field(default=None, gt=0)
    # Which of the machine's GPUs runs may use, by nvidia-smi index (D-8); None: the first gpu_limit.
    gpus: list[int] | None = None
    # A machine reached through another one, USER@HOST[:PORT]: logged in to with the same key or
    # password, its host key checked as strictly as the machine's (D-11; docs/ssh.md, "Jump host").
    jump: str | None = None

    @field_validator("workdir")
    @classmethod
    def own_folder(cls, value):
        # A folder of its own below home, so the runner's files never mix with the user's.
        parts = PurePosixPath(value).parts
        if not parts or PurePosixPath(value).is_absolute() or any(part in {".", ".."} for part in parts):
            raise ValueError("workdir must be a folder below the home folder, such as .compute-runner")
        return PurePosixPath(value).as_posix()

    @field_validator("gpus")
    @classmethod
    def distinct_devices(cls, value):
        if value is not None and (not value or len(set(value)) != len(value) or min(value) < 0):
            raise ValueError("gpus must name distinct GPU indexes, such as 0,2")
        return value

    @field_validator("jump")
    @classmethod
    def one_hop(cls, value):
        if value is not None and not JUMP.match(value):
            raise ValueError("jump must be USER@HOST or USER@HOST:PORT")
        return value

    @property
    def jump_hop(self) -> tuple[str, str, int] | None:
        """The jump host as (user, host, port), or None for a direct connection."""
        if self.jump is None:
            return None
        found = JUMP.match(self.jump)
        return found["user"], found["host"], int(found["port"] or 22)


class Account(Model):
    """One set of credentials on one provider. Provider-specific limits are checked by its adapter."""

    provider: ProviderName = "kaggle"
    # The account's name: the Kaggle username, or a name chosen for an SSH machine.
    user: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    # An older configuration's credentials file for this account; account add now saves secrets in
    # the credentials file (see credentials.py), which takes precedence. With neither, the
    # provider's standard discovery applies.
    credentials: Path | None = None
    cpu_limit: int = Field(default=5, ge=0)
    gpu_limit: int = Field(default=1, ge=0)
    ssh: SshSettings | None = None

    @model_validator(mode="before")
    @classmethod
    def ssh_defaults(cls, data):
        # A machine offers GPU slots only when the user says how many GPUs it has, or which.
        if isinstance(data, dict) and data.get("provider") == "ssh" and data.get("gpu_limit") is None:
            gpus = (data.get("ssh") or {}).get("gpus") if isinstance(data.get("ssh"), dict) else None
            data = {**data, "gpu_limit": len(gpus) if gpus else 0}
        return data

    @model_validator(mode="after")
    def provider_settings(self):
        if (self.provider == "ssh") != (self.ssh is not None):
            raise ValueError("SSH accounts, and only they, need host settings")
        if self.provider == "ssh" and self.credentials is not None:
            raise ValueError("SSH accounts take a key or password file, not credentials")
        if self.ssh and self.ssh.gpus is not None and self.gpu_limit > len(self.ssh.gpus):
            raise ValueError(f"gpu_limit is {self.gpu_limit}, but gpus names only {len(self.ssh.gpus)} GPUs")
        return self

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.user}"

    @property
    def gpu_devices(self) -> list[int]:
        """The GPU indexes an SSH account's runs may use: its gpus, else the first gpu_limit (D-8)."""
        if self.ssh and self.ssh.gpus is not None:
            return list(self.ssh.gpus)
        return list(range(self.gpu_limit))


class Config(Model):
    # In order of preference; the first is the default.
    accounts: list[Account] = Field(default_factory=list)
    # When a job cannot start on its account: never move it, suggest another account, or move it.
    failover: Literal["off", "ask", "auto"] = "ask"
    # Where jobs not pinned to an account start: the preferred account that can start them
    # (preference), or wherever earlier runs say they finish soonest (estimate; D-6).
    placement: Literal["preference", "estimate"] = "preference"
    poll_seconds: float = Field(default=30, ge=1)
    discovery_seconds: float = Field(default=300, ge=1)
    retry_seconds: float = Field(default=60, ge=1)
    reconcile_seconds: float = Field(default=300, ge=1)
    # Broad log redaction and locked-down output downloads; see docs/operations.md, "Strict mode".
    strict: bool = False
    # Parent of the experiment folders; None puts results/ beside each workload's code.
    results_dir: Path | None = None
    # Copy a dataset the job's account cannot read from an account that can; see docs/accounts.md,
    # "Datasets across accounts".
    transfer: bool = False
    # Days after a job finished before the worker deletes its local leftovers and queue record;
    # None keeps them until a cleanup. See docs/operations.md, "Cleanup".
    retention_days: float | None = Field(default=None, gt=0)
    # Continue a resumable job from its checkpoint when its machine was lost after the workload
    # started (cause lost); see docs/operations.md, "Lost runs".
    auto_continue: bool = False
    state_dir: Path = Field(default_factory=lambda: application_dir("STATE"))

    @model_validator(mode="before")
    @classmethod
    def upgrade(cls, data):
        # Configurations saved before multiple accounts named a single Kaggle owner.
        if isinstance(data, dict) and "owner" in data:
            data = dict(data)
            legacy = {key: data.pop(key) for key in ("owner", "cpu_limit", "gpu_limit") if key in data}
            if legacy["owner"] and not data.get("accounts"):
                data["accounts"] = [{"user": legacy.pop("owner"), **legacy}]
        return data

    @model_validator(mode="after")
    def validate_accounts(self):
        ids = [account.id for account in self.accounts]
        if len({i.casefold() for i in ids}) != len(ids):
            raise ValueError("Accounts must be unique")
        self.state_dir = self.state_dir.expanduser().resolve()
        if self.results_dir is not None:
            self.results_dir = self.results_dir.expanduser().absolute()
        return self

    @classmethod
    def read(cls) -> Config:
        """The saved configuration (paths.config_path), or the defaults when there is none."""
        path = config_path()
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def account(self, account_id: str | None = None) -> Account:
        """The named account, or the default one."""
        if not self.accounts:
            raise ValueError("No account is configured; run: compute-runner account add kaggle USERNAME")
        if account_id is None:
            return self.accounts[0]
        for account in self.accounts:
            if account.id.casefold() == account_id.casefold():
                return account
        raise ValueError(
            f"Unknown account {account_id}; configured: {', '.join(a.id for a in self.accounts)}"
        )


JobState = Literal[
    "queued",
    "preparing",
    "submitting",
    "remote_queued",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "blocked",
    "needs_attention",
]
TERMINAL = {"succeeded", "failed", "cancelled"}
# May hold a remote run, and so an account's slot.
ACTIVE = {"submitting", "remote_queued", "running", "needs_attention"}
# Waiting to start on their account.
PENDING = {"queued", "preparing"}
# Without a possible remote run, so they can change account.
MOVABLE = {"queued", "preparing", "blocked"}
# Settled without operator action, apart from download retries.
HALTED = {"blocked", "needs_attention"}
# Download states of a job whose outputs are saved, or not wanted (disabled).
COLLECTED = {"complete", "disabled"}


def slim_snapshot(snapshot: dict) -> dict:
    """A job's snapshot as its record keeps it: bundles by digest and size, without file lists.

    Each bundle's manifest holds its list once (see bundle.bundle_manifest); kept in records, the
    lists were most of the queue's bytes, repeated in every job of an experiment and rewritten by
    every update.
    """
    bundles = {"source": snapshot.get("source"), **(snapshot.get("inputs") or {})}
    if not any(isinstance(bundle, dict) and "files" in bundle for bundle in bundles.values()):
        return snapshot

    def slim(bundle):
        return {key: value for key, value in bundle.items() if key != "files"}

    slimmed = {"inputs": {alias: slim(bundle) for alias, bundle in (snapshot.get("inputs") or {}).items()}}
    if snapshot.get("source") is not None:
        slimmed["source"] = slim(snapshot["source"])
    return snapshot | slimmed


def checked_states(states) -> list[str] | None:
    """Job states named by a caller, sorted and without repeats; None stays None (every state)."""
    if states is None:
        return None
    known = get_args(JobState)
    if isinstance(states, str) or not states or not set(states) <= set(known):
        raise ValueError(f"States must be a nonempty list of: {', '.join(known)}")
    return sorted(set(states))


# Why a run that did not succeed ended: its workload exited non-zero, it ran out of time, it was
# cancelled, its memory limit killed it, its setup (restoring files, installing requirements)
# failed, or it ended without recording a result (lost: a machine restarted or a supervisor died).
Cause = Literal["workload", "timeout", "cancelled", "out_of_memory", "setup", "lost"]
# Attempts with no run left to follow: the provider refused it, or it was lost before its workload
# started and the job launched again.
ENDED = {"rejected", "lost"}


class Attempt(Model):
    number: int
    account: str
    ref: str
    url: str | None = None
    state: Literal["submitting", "accepted", "rejected", "uncertain", "lost"] = "submitting"
    started_at: float = Field(default_factory=time.time)
    # When the worker saw the provider accept the run, report it running, and report it ended; on
    # the worker's clock, so they are as coarse as its polling.
    accepted_at: float | None = None
    running_at: float | None = None
    finished_at: float | None = None
    cause: Cause | None = None
    error: str | None = None


class JobRecord(Model):
    id: str
    spec: JobSpec
    snapshot: dict
    account: str
    state: JobState = "queued"
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    attempts: list[Attempt] = Field(default_factory=list)
    remote_state: str | None = None
    wait_reason: str | None = None
    # Set while the job waits and another account could start it now (failover "ask").
    suggested_account: str | None = None
    # That account cannot read some of the job's datasets, so moving there copies them.
    suggested_transfer: bool = False
    error: str | None = None
    next_action_at: float = 0
    finished_at: float | None = None
    download_state: Literal["pending", "downloading", "complete", "error", "disabled"] = "pending"
    download_error: str | None = None
    download_retry_at: float = 0
    download_failures: int = 0
    upload_refs: dict[str, str] = Field(default_factory=dict)
    # The run folder, fixed at submission: EXPERIMENT/NNN_TIMESTAMP, or results/ID in the state
    # directory for jobs saved before experiment folders (run is None).
    result_dir: Path
    run: int | None = None
    parent_id: str | None = None
    # May copy datasets its account cannot read from an account that can.
    transfer: bool = False
    # Its account was named by whoever asked for it (submit, retry or continue with an account, or
    # move), so placement never moves it (D-6); failover still may, as its policy says.
    pinned: bool = False
    # Datasets copied for this job: {alias: {"source": ..., "digest": ..., "bytes": ...}}.
    transfers: dict[str, dict] = Field(default_factory=dict)

    @field_validator("snapshot")
    @classmethod
    def _slim(cls, snapshot: dict) -> dict:
        return slim_snapshot(snapshot)

    @model_validator(mode="before")
    @classmethod
    def upgrade(cls, data):
        # Records saved before multiple accounts name a Kaggle owner instead of an account.
        if isinstance(data, dict) and "owner" in data:
            data = dict(data)
            account = "kaggle:" + data.pop("owner")
            data["account"] = account
            data["attempts"] = [
                {"account": account, "url": f"https://www.kaggle.com/code/{attempt['ref']}"} | attempt
                for attempt in data.get("attempts", [])
            ]
        return data

    @classmethod
    def new(cls, spec: JobSpec, snapshot: dict, account: str, experiment: Path, parent=None, *, pinned=False):
        """A new job of the experiment folder, whose run folder is numbered when its batch commits.

        pinned says the request named account, so placement never moves the job; a rerun of a
        pinned parent stays pinned. A rerun of parent on its own account keeps the dataset copies
        the user allowed there.
        """
        return cls(
            id=uuid.uuid4().hex,
            spec=spec,
            snapshot=snapshot,
            account=account,
            result_dir=experiment,
            download_state="pending" if spec.auto_download else "disabled",
            parent_id=parent and parent.id,
            transfer=bool(parent and parent.transfer and parent.account == account),
            pinned=pinned or bool(parent and parent.pinned),
        )

    @property
    def remote_ref(self) -> str | None:
        """The latest attempt's remote run, unless it has none left to follow (see ENDED)."""
        return self.attempts[-1].ref if self.attempts and self.attempts[-1].state not in ENDED else None

    @property
    def url(self) -> str | None:
        return self.attempts[-1].url if self.remote_ref else None

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    @property
    def pool(self) -> Pool:
        return self.spec.pool

    @property
    def movable(self) -> bool:
        """It has no possible remote run, so it can change account."""
        return self.state in MOVABLE

    @property
    def collected(self) -> bool:
        """It finished and its outputs are saved, or not wanted: nothing more comes from it."""
        return self.terminal and self.download_state in COLLECTED

    @property
    def legacy_folder(self) -> bool:
        """It was saved before run folders: its result_dir is results/ID in the state directory
        (see results.run_dir)."""
        return self.run is None

    @property
    def derived_inputs(self) -> dict[str, str]:
        """Its input bundles made from other jobs' downloaded outputs (job: inputs), which can be
        remade from there while those outputs last: {digest: "ID[/PATH]"}."""
        return {
            bundle["digest"]: reference[1]
            for alias, bundle in self.snapshot["inputs"].items()
            if (reference := input_reference(self.spec.inputs.get(alias))) and reference[0] == "job"
        }

    def bundles(self, *, uploads: bool = False, copies: bool = True) -> dict[str, dict]:
        """The local bundles it uses, by upload key: "input:ALIAS" for its local inputs and, with
        copies, for its dataset copies (transfers), then "source".

        uploads keeps those that travel to its account as bundles: a single file's source travels
        inside the launch package instead (see launch.launch_config).
        """
        found = {"input:" + alias: bundle for alias, bundle in self.snapshot["inputs"].items()}
        if copies:
            found |= {"input:" + alias: bundle for alias, bundle in self.transfers.items()}
        if not (uploads and self.snapshot["single_file"]):
            found["source"] = self.snapshot["source"]
        return found

    @property
    def lost_attempts(self) -> int:
        """How many of its runs were lost before their workload started (see worker.polling)."""
        return sum(attempt.state == "lost" for attempt in self.attempts)

    @property
    def outstanding(self) -> bool:
        """Its latest attempt may still run remotely, so it holds a slot on that attempt's account."""
        return bool(
            self.attempts
            and self.attempts[-1].state in {"submitting", "accepted", "uncertain"}
            and not self.terminal
        )

    def settled(self, *, downloads: bool = True) -> bool:
        """Nothing further happens without operator action, apart from download retries."""
        if self.state in HALTED:
            return True
        return self.terminal and (not downloads or self.download_state in COLLECTED | {"error"})


class BatchRecord(Model):
    id: str
    created_at: float
    jobs: list[JobRecord]
    replayed: bool = False

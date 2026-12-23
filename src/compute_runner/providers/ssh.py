"""SSH adapter: runs workloads on a machine you can log in to, as your user, under a supervisor.

Everything happens in one work directory on the machine (see ssh_remote for its layout). The
adapter uploads a helper script there and asks it, over the same SSH connection, to unpack
bundles, start runs detached from the connection, and report their state (RemoteHelper).
Downloads use SFTP. Logins, host keys and SFTP sessions are ssh_connection's.
"""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import json
import posixpath
import re
import shlex
import stat
import time
from pathlib import Path

from .. import runtime
from ..bundle import PAYLOAD, bundle_payload
from ..files import atomic_json, atomic_write
from ..models import Account, JobRecord, JobSpec, SshSettings
from . import RemoteError
from .base import Artifact, Inventory, Provider, busy_gpus, other_processes
from .launch import launch_config, write_launcher
from .ssh_remote import ARTIFACT_FOLDERS, HELPER_GONE_EXIT, STOP_GRACE_SECONDS, TRANSIENT_EXIT

HELPER = Path(__file__).with_name("ssh_remote.py")
LOG_TAIL_BYTES = 256 * 1024
COMMAND_SECONDS = 600
LONG_COMMAND_SECONDS = 6 * 3600
LONG = {"unpack", "files", "version", "artifacts", "remove", "part"}
STATES = {"queued", "running", "succeeded", "failed", "cancelled"}
# How much of a file one read or write moves, in bytes.
CHUNK = runtime.MIB
# How often logs --follow reads what a run's log gained, in seconds.
FOLLOW_SECONDS = 2

# NAME:/PATH#FINGERPRINT as resolve_dataset pins it; NAME: and #FINGERPRINT are optional.
PINNED = re.compile(r"^(?:(?P<machine>[A-Za-z0-9_-]+):)?(?P<path>/.*?)(?:#(?P<version>[0-9a-f]{16}))?$")


def _location(ref: str) -> tuple[str | None, str]:
    """The machine a reference names, if any, and its path."""
    match = PINNED.match(ref)
    if match is None:
        raise ValueError(f"Not a path on an SSH machine: {ref}")
    return match["machine"], match["path"]


def _path(ref: str) -> str:
    return _location(ref)[1]


class RemoteHelper:
    """The work directory on the machine and the helper script that acts in it, over a connection
    (ssh_connection.SshConnection): its layout, calls to the helper, and uploads into it."""

    def __init__(self, connection, settings: SshSettings):
        self.connection = connection
        self.settings = settings
        self._workdir = None
        self._script = None  # The helper's path, and the login it was checked on (see script).

    @property
    def workdir(self) -> str:
        """The absolute work directory on the machine."""
        if self._workdir is None:
            with self.connection.sftp_session(f"Finding the home folder on {self.connection.name}") as sftp:
                home = sftp.normalize(".")
            self._workdir = posixpath.join(home, self.settings.workdir)
        return self._workdir

    @property
    def runs(self) -> str:
        """The folder of run folders on the machine."""
        return posixpath.join(self.workdir, "runs")

    def run_dir(self, ref) -> str:
        return posixpath.join(self.runs, ref)

    def bundle_dir(self, digest) -> str:
        return posixpath.join(self.workdir, "bundles", digest)

    def script(self) -> str:
        """Upload runtime.py with the helper appended, once per version, and return its path.

        It is checked again after each new login of the connection, which may reach a machine that
        changed meanwhile. After uploading a new version, the versions no process runs are removed,
        as housekeeping that never fails the call it happens in.
        """
        if self._script is None or self._script[1] != self.connection.logins:
            code = Path(runtime.__file__).read_text() + "\n" + HELPER.read_text()
            name = f"kgr_helper_{hashlib.sha256(code.encode()).hexdigest()[:16]}.py"
            path = posixpath.join(self.workdir, "lib", name)
            uploaded = False
            with self.connection.sftp_session(f"Uploading the helper to {self.connection.name}") as sftp:
                self.mkdirs(sftp, posixpath.dirname(path))
                try:
                    sftp.stat(path)
                except FileNotFoundError:
                    self.put_bytes(sftp, code.encode(), path)
                    uploaded = True
            self._script = (path, self.connection.logins)
            if uploaded:
                with contextlib.suppress(RemoteError):
                    self.call("prune_helpers", current=path)
        return self._script[0]

    def call(self, command, **arguments):
        """Run a helper command on the machine and return its JSON answer."""
        helper = self.script()
        quoted = [
            shlex.quote(part) for part in [self.settings.python, helper, command, json.dumps(arguments)]
        ]
        # The helper's file is checked first: another runner's upload of its version may have pruned it.
        # The login shell runs the line; test and || work alike in sh, bash, zsh and csh (own knowledge).
        line = f"test -f {quoted[1]} || exit {HELPER_GONE_EXIT}; {' '.join(quoted)}"
        # Unpacking, hashing outputs and fingerprinting folders scale with the data.
        code, output, error = self.connection.run(
            line, timeout=LONG_COMMAND_SECONDS if command in LONG else COMMAND_SECONDS
        )
        if code == HELPER_GONE_EXIT:  # A passing failure: the next call uploads the helper again.
            self._script = None
            raise RemoteError(f"{command} on {self.connection.name} failed: the helper {helper} is gone")
        if code != 0:
            detail = (
                f"{command} on {self.connection.name} failed: "
                + (error.strip().splitlines() or ["no output"])[-1]
            )
            if code == TRANSIENT_EXIT:
                raise RemoteError(detail)
            raise RemoteError(detail, "invalid", definitive=True)
        # The answer is the last line: login scripts may print before it.
        lines = output.strip().splitlines()
        if not lines:
            raise RemoteError(f"{command} on {self.connection.name} gave no answer")
        return json.loads(lines[-1])

    @staticmethod
    def mkdirs(sftp, path):
        parts, current = path.strip("/").split("/"), ""
        for part in parts:
            current += "/" + part
            try:
                sftp.stat(current)
            except FileNotFoundError:
                sftp.mkdir(current, mode=0o700)

    @staticmethod
    def put_bytes(sftp, data, path):
        temporary = f"{path}.{time.time_ns()}.part"
        with sftp.open(temporary, "wb") as stream:
            stream.write(data)
        sftp.posix_rename(temporary, path)

    def upload(self, local: Path, remote: str, action: str):
        """Send a file to remote through remote.part, continuing what a dropped connection left there.

        A part is continued only when it is no longer than the file and the file's first bytes have
        its SHA-256: an archive built again may differ byte for byte (own reasoning: bundle.py fixes
        zip timestamps, but compression need not give the same bytes in every build). It is opened
        for writing at its end rather than with SFTP's append flag, which some servers ignore (own
        knowledge). Only a part of the file's full size becomes remote.
        """
        part = remote + ".part"
        size = local.stat().st_size
        found = self.call("part", path=part)
        resume = 0 < found["bytes"] <= size and runtime.file_digest(local, found["bytes"]) == found["sha256"]
        offset = found["bytes"] if resume else 0
        with self.connection.sftp_session(action) as sftp:
            self.mkdirs(sftp, posixpath.dirname(remote))
            with sftp.open(part, "r+b" if resume else "wb") as stream, local.open("rb") as source:
                stream.set_pipelined(True)
                stream.seek(offset)
                source.seek(offset)
                while chunk := source.read(CHUNK):
                    stream.write(chunk)
            if sftp.stat(part).st_size != size:
                raise RemoteError(f"{action} failed: {part} does not have the size of {local.name}")
            sftp.posix_rename(part, remote)


class SshProvider(Provider):
    title = "SSH"
    secret_fields = frozenset({"key", "password", "passphrase"})
    reference_form = "MACHINE:/ABSOLUTE/PATH on that machine"
    gpu_time_limited = False
    default_login = "ssh-agent and ~/.ssh"
    # How long a stopped workload may take to exit after SIGTERM before it is killed.
    stop_grace_seconds = STOP_GRACE_SECONDS
    # How often the supervisor samples a run and saves its usage (runtime.INTERVALS when None).
    usage_intervals = None

    def __init__(self, account: Account, state_dir: Path, *, strict=False):
        # Imported here, so that reading this class's attributes does not load paramiko.
        from .ssh_connection import SshConnection

        super().__init__(account, state_dir, strict=strict)
        self.settings = account.ssh
        self.connection = SshConnection(account)
        self.helper = RemoteHelper(self.connection, self.settings)

    def check(self, spec: JobSpec):
        if not spec.internet:
            raise ValueError("SSH machines cannot block network access; set internet: true for SSH accounts")
        if spec.accelerator:
            raise ValueError("SSH machines take gpu: true, not an accelerator ID")
        if spec.gpu and self.account.gpu_limit == 0:
            raise ValueError(f"{self.account.id} has no GPU slots; add them with account add --gpu-limit N")
        if spec.datasets:
            raise ValueError("SSH jobs take data as inputs, such as inputs: {data: 'ssh:/path/on/machine'}")

    def url(self, ref):
        address = (
            f"{self.settings.host}:{self.settings.port}" if self.settings.port != 22 else self.settings.host
        )
        return f"ssh://{self.settings.username}@{address}/~/{self.settings.workdir}/runs/{ref}"

    def ensure_bundle(self, bundle) -> str | None:
        """Upload the bundle once and unpack it verified; its digest is its reference.

        Unpacking verifies every file against the digest, and then the archive is removed.
        """
        digest = bundle["digest"]
        target = self.helper.bundle_dir(digest)
        if self.helper.call("bundle_ready", target=posixpath.join(target, "files"))["ready"]:
            return digest
        archive = posixpath.join(target, PAYLOAD)
        self.helper.upload(bundle_payload(self.state_dir, digest), archive, f"Uploading bundle {digest[:12]}")
        self.helper.call("unpack", archive=archive, digest=digest, target=posixpath.join(target, "files"))
        return digest

    def resolve_dataset(self, ref):
        """A path on this machine, readable when it exists; pinned as NAME:PATH#FINGERPRINT.

        A path on another machine is not readable here, even if the same path exists.
        """
        machine, path = _location(ref)
        if machine is not None and machine.casefold() != self.account.user.casefold():
            return None
        found = self.helper.call("version", path=path)
        return f"{self.account.user}:{path}#{found['version']}" if found["exists"] else None

    def fetch_dataset(self, ref, destination: Path):
        """Copy a file or folder from this machine, as plain files."""
        with self.connection.sftp_session(f"Copying {ref} from {self.connection.name}") as sftp:
            self._get_tree(sftp, _path(ref), destination)

    def _get_tree(self, sftp, path, destination):
        """Copy path as the job on this machine sees it: links to files count as the files.

        Broken links are left out, as the fingerprint leaves them out. Links to folders could
        loop, so they are refused.
        """
        if stat.S_ISREG(sftp.stat(path).st_mode):
            sftp.get(path, str(destination / posixpath.basename(path)))
            return
        for entry in sftp.listdir_attr(path):
            child = posixpath.join(path, entry.filename)
            mode = entry.st_mode
            if stat.S_ISLNK(mode):
                try:
                    mode = sftp.stat(child).st_mode
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(mode):
                    raise ValueError(f"Links to folders cannot be copied: {child}")
            if stat.S_ISDIR(mode):
                (destination / entry.filename).mkdir()
                self._get_tree(sftp, child, destination / entry.filename)
            elif stat.S_ISREG(mode):
                sftp.get(child, str(destination / entry.filename))
            else:
                raise ValueError(f"Only files and folders can be copied: {child}")

    def stage(self, job: JobRecord, number: int) -> str:
        """Build the launch package locally; paths in it are relative to the run's folder."""
        ref = self.launch_name(job, number)
        folder = self.attempt_folder(job, number)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        snapshot = job.snapshot
        inputs = {
            alias: dict(local=f"../../bundles/{bundle['digest']}/files", digest=bundle["digest"])
            for alias, bundle in self.bundled_inputs(job)
        }
        # Not copied, so paths on this machine.
        inputs |= {alias: dict(path=_path(ref)) for alias, ref in self.attached_inputs(job).items()}
        source = f"../../bundles/{snapshot['source']['digest']}/files"
        # The supervisor installs the requirements, from the unpacked source, before the runtime starts.
        location = {"working_root": "working", "supervised": True, "requirements_installed": True}
        if not snapshot["single_file"]:
            location["source_local"] = source
        config = launch_config(job, self.state_dir, inputs, **location)
        code_file = write_launcher(job, config, folder, self.state_dir)
        requirements = job.spec.requirements
        settings = dict(
            kind=snapshot["kind"],
            code_file=code_file,
            requirements=requirements and posixpath.join(source, runtime.safe_relative(requirements)),
            timeout_seconds=job.spec.timeout_seconds,
            stop_grace_seconds=self.stop_grace_seconds,
            gpu=job.spec.gpu,
            scope=self.settings.scope,
            memory_limit=job.spec.memory_limit or self.settings.memory_limit,
            core_limit=job.spec.core_limit or self.settings.core_limit,
            usage_intervals=self.usage_intervals,
        )
        atomic_json(folder / "run.json", settings)
        return ref

    def submit(self, job: JobRecord) -> None:
        attempt = job.attempts[-1]
        run = self.helper.run_dir(attempt.ref)
        folder = self.attempt_folder(job, attempt.number)
        # Until the start command runs, nothing can have launched: failures are definitive.
        try:
            env = {"CUDA_VISIBLE_DEVICES": self._free_gpu() if job.spec.gpu else ""}
            with self.connection.sftp_session("Uploading the launch package") as sftp:
                self.helper.mkdirs(sftp, posixpath.join(run, "working"))
                for path in sorted(folder.iterdir()):
                    if path.is_file():
                        self.helper.put_bytes(sftp, path.read_bytes(), posixpath.join(run, path.name))
        except RemoteError as error:
            raise RemoteError(str(error), error.kind, definitive=True) from error
        self.helper.call("start", run=run, env=env)

    def _free_gpu(self) -> str:
        """The GPU a new run gets, from a reading made now (D-8): of those the account may use, a free
        one (GpuUse.free: no run of this runner holds it and no other process uses it, or its processes
        cannot be read), the first by GpuUse.most_free_first. The worker's discovery may be minutes old.
        """
        gpus = self.inventory().gpus
        free = [gpu for gpu in gpus if gpu.free]
        if not free:
            busy = busy_gpus(gpus)
            message = f"Every GPU on {self.account.id} is in use"
            if busy:
                message += f": {other_processes(busy, len(gpus))}"
            raise RemoteError(message, "capacity", definitive=True)
        return str(min(free, key=lambda gpu: gpu.most_free_first()).index)

    def _gpus(self, found: dict) -> list[dict]:
        """The GPUs runs may use, as JSON (GpuUse.from_json), from the helper's inventory: each one's use as
        nvidia-smi lists it (see ssh_remote.gpu_use; unknown for one it does not list), and ours when
        a run of this runner holds it."""
        listed = {gpu["index"]: gpu for gpu in found["gpus"]}
        held = {run["gpu"] for run in found["runs"].values()}
        return [
            {"index": index, **listed.get(index, {}), "ours": str(index) in held}
            for index in self.account.gpu_devices
        ]

    def status(self, ref):
        found = self.helper.call("status", run=self.helper.run_dir(ref))
        # A package uploaded but never started is no run either.
        if found.get("missing") or found["state"] == "staged":
            raise RemoteError(f"No run {ref} on {self.connection.name}", "missing", definitive=True)
        state = found["state"] if found["state"] in STATES else None
        return dict(
            state=state,
            detail=found["state"],
            error=found.get("error"),
            cause=found.get("cause"),
            workload_started=found.get("workload_started"),
        )

    def cancel(self, ref, job_id):
        """Signal the supervisor, which stops every process of the run; polling sees the end."""
        self.helper.call("cancel", run=self.helper.run_dir(ref))
        return False

    def active_runs(self):
        return {ref: run["resource"] for ref, run in self.helper.call("runs", root=self.helper.runs).items()}

    def quota(self):
        """No GPU time limit; GPU slots are the account's gpu_limit."""
        return {"gpu": {"available_seconds": None} if self.account.gpu_limit else None, "refresh_at": None}

    def info(self) -> dict:
        """Python version, home folder, GPUs (names, and each one's use: gpu_use), and whether runs get a
        scope of their own (linger, scope)."""
        return self.helper.call("info", root=self.helper.runs)

    def inventory(self) -> Inventory:
        """The machine's runs, the memory available to new work and the use of the GPUs runs may use,
        in one helper call (D-8); info, which also probes scopes, is for doctor."""
        found = self.helper.call("inventory", root=self.helper.runs)
        return self._inventory(
            {ref: run["resource"] for ref, run in found["runs"].items()},
            devices=[gpu["name"] for gpu in found["gpus"]],
            memory_available=found["memory_available"],
            gpus=self._gpus(found),
        )

    def diagnose(self) -> dict:
        found = super().diagnose()
        found["machine"] = machine = self.info()
        if warning := self._setup_warning(machine):
            found["warning"] = warning
        return found

    def _setup_warning(self, machine) -> str | None:
        if tuple(map(int, machine["python"].split(".")[:2])) < (3, 9):
            return f"Python {machine['python']} on the machine; runs need 3.9 or newer"
        devices = self.account.gpu_devices
        listed = {gpu["index"]: gpu for gpu in machine["gpu_use"]}
        if missing := [str(index) for index in devices if index not in listed]:
            allowed = ", ".join(map(str, devices))
            return f"Runs may use GPUs {allowed}, but nvidia-smi does not list {', '.join(missing)}"
        if any(listed[index]["foreign"] is None for index in devices):
            return (
                "nvidia-smi does not list the processes using the GPUs, so admission counts only this "
                "runner's runs on them"
            )
        if self.settings.scope and not machine["scope"]:
            remedy = (
                "'systemd-run --user --scope' fails there"
                if machine["linger"]
                else "your systemd manager there does not linger; run 'loginctl enable-linger' on the machine"
            )
            return f"Runs are measured approximately and their limits are not enforced: {remedy}"
        return None

    def artifacts(self) -> list[Artifact]:
        """Run folders, unpacked bundles and shared environments in the work directory; an
        environment's modified_at is its last use."""
        found = self.helper.call("artifacts", root=self.helper.workdir)
        return [
            Artifact(
                kind,
                item["name"],
                item["bytes"],
                item["modified_at"],
                attempt=item["name"] if kind == "run" else None,
                digest=item["name"] if kind == "bundle" else None,
            )
            for kind, items in found.items()
            for item in items
        ]

    def delete_artifact(self, artifact: Artifact) -> None:
        if artifact.kind not in ARTIFACT_FOLDERS:
            return super().delete_artifact(artifact)
        self.helper.call("remove", root=self.helper.workdir, kind=artifact.kind, name=artifact.name)

    def _read(self, ref, *, tail=None):
        with self.connection.sftp_session(f"Reading the log of {ref}") as sftp:
            try:
                with sftp.open(posixpath.join(self.helper.run_dir(ref), "run.log"), "rb") as stream:
                    if tail is not None:
                        size = stream.stat().st_size
                        stream.seek(max(0, size - tail))
                    return stream.read().decode(errors="replace")
            except FileNotFoundError:
                return ""

    def _live_log(self, ref):
        return self._read(ref, tail=LOG_TAIL_BYTES)

    def _logs(self, ref, *, follow=False):
        if not follow:
            yield self._read(ref)
            return
        # Read only what was appended, and never split a UTF-8 character between reads.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        offset = 0
        with self.connection.sftp_session(f"Following the log of {ref}") as sftp:
            while True:
                finished = self.status(ref)["state"] not in {"queued", "running"}
                data = self._appended(sftp, ref, offset)
                offset += len(data)
                if text := decoder.decode(data, final=finished):
                    yield text
                if finished:
                    return
                time.sleep(FOLLOW_SECONDS)

    def _appended(self, sftp, ref, offset) -> bytes:
        """What a run's log gained after offset; nothing before the log exists."""
        try:
            with sftp.open(posixpath.join(self.helper.run_dir(ref), "run.log"), "rb") as stream:
                stream.seek(offset)
                return stream.read()
        except FileNotFoundError:
            return b""

    def download(self, ref, sink):
        """Give sink the log and the outputs it wants; the machine reads only those, once each.

        Files are hashed here as they arrive, and sink.saved gets that SHA-256.
        """
        run = self.helper.run_dir(ref)
        sink.log(self._read(ref))
        listed = self.helper.call("files", root=posixpath.join(run, "working"))["files"]
        with self.connection.sftp_session(f"Downloading outputs of {ref}") as sftp:
            for item in listed:
                target = sink.target(item["name"])
                if target is None:
                    continue
                digest = hashlib.sha256()
                chunks = _checked(sftp, posixpath.join(run, "working", item["name"]), item, digest)
                atomic_write(target, chunks, check_space=True, expected_bytes=item["bytes"])
                sink.saved(item["name"], target, digest.hexdigest())


def _checked(sftp, path, item, digest):
    """Yield a listed file's bytes, adding them to digest. Fail before the file replaces the saved
    one if the bytes that arrived, or the file on the machine now, differ from the listing in size,
    or the file in modification time.

    SFTP gives modification times in whole seconds (own knowledge: protocol version 3, which
    paramiko speaks), so a rewrite that keeps the size within the second it was listed in goes unseen.
    """
    size = 0
    with sftp.open(path, "rb") as stream:
        stream.prefetch()
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
            size += len(chunk)
            yield chunk
    now = sftp.stat(path)
    if {size, now.st_size} != {item["bytes"]} or int(now.st_mtime) != item["mtime_ns"] // 10**9:
        raise RemoteError(f"{item['name']} changed while it was downloaded; retrying later")

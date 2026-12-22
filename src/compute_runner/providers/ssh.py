"""SSH adapter: runs workloads on a machine you can log in to, as your user, under a supervisor.

Everything happens in one work directory on the machine (see ssh_remote for its layout). The
adapter uploads a helper script there and asks it, over the same SSH connection, to unpack
bundles, start runs detached from the connection, and report their state. Downloads use SFTP.
"""

from __future__ import annotations

import base64
import codecs
import contextlib
import hashlib
import json
import posixpath
import re
import shlex
import socket
import stat
import threading
import time
from pathlib import Path

from .. import runtime
from ..bundle import PAYLOAD, bundle_payload
from ..credentials import credentials_path, login_secrets
from ..models import Account, JobRecord, JobSpec
from ..security import redact_secrets
from ..store import atomic_json, atomic_write, config_path
from . import RemoteError
from .base import Artifact, Inventory, Provider, busy_gpus, other_processes
from .launch import launch_config, write_launcher
from .ssh_remote import ARTIFACT_FOLDERS, HELPER_GONE_EXIT, TRANSIENT_EXIT

try:
    import paramiko
except ImportError:  # The ssh extra is optional; Kaggle-only installations do without it.
    paramiko = None

# How a lost connection shows up during SFTP: a transient failure, never a verdict on the job.
TRANSPORT_ERRORS = (OSError, EOFError) + ((paramiko.SSHException,) if paramiko else ())

HELPER = Path(__file__).with_name("ssh_remote.py")
LOG_TAIL_BYTES = 256 * 1024
COMMAND_SECONDS = 600
LONG_COMMAND_SECONDS = 6 * 3600
LONG = {"unpack", "files", "version", "artifacts", "remove", "part"}
STATES = {"queued", "running", "succeeded", "failed", "cancelled"}
# How much of a file one read or write moves, in bytes.
CHUNK = 1024 * 1024


def known_hosts_path() -> Path:
    """Host keys accepted with --trust-new-host or account import, beside the configuration."""
    return config_path().parent / "known_hosts"


def _need_paramiko():
    if paramiko is None:
        raise RemoteError("SSH accounts need the ssh extra: pip install 'compute-runner[ssh]'", "invalid")


def _active(client) -> bool:
    """Whether a client's connection is still up."""
    transport = client.get_transport()
    return transport is not None and transport.is_active()


def _host_key_name(host: str, port: int) -> str:
    """A host's name in known_hosts, as ssh writes it."""
    return host if port == 22 else f"[{host}]:{port}"


def _account_host(account: Account, jump: bool) -> str | None:
    """The known_hosts name of an SSH account's machine, or with jump its jump host's (None without one).

    The machine keeps its own name behind a jump host, as with OpenSSH's ProxyJump (own knowledge).
    """
    if not jump:
        return _host_key_name(account.ssh.host, account.ssh.port)
    return _host_key_name(*account.ssh.jump_hop[1:]) if account.ssh.jump else None


def _changed_host_key(name: str) -> RemoteError:
    return RemoteError(
        f"The host key of {name} does not match the saved one. If the machine was reinstalled, "
        "remove its old key from known_hosts and trust it again; otherwise do not connect",
        "auth",
        definitive=True,
    )


def _known_host_keys(name: str) -> dict:
    """The host keys known for a machine, by type: ~/.ssh/known_hosts and the runner's own."""
    known = paramiko.HostKeys()
    for path in (Path("~/.ssh/known_hosts").expanduser(), known_hosts_path()):
        if path.is_file():
            known.load(str(path))
    return dict(known.lookup(name) or {})


def _remember_host_keys(name: str, keys: dict) -> bool:
    """Save a machine's host keys unless keys are known for it already; True when saved.

    Known keys must share a type with these and match them: a host key that changed is refused.
    """
    saved = _known_host_keys(name)
    if saved:
        shared = saved.keys() & keys.keys()
        if not shared or any(saved[kind] != keys[kind] for kind in shared):
            raise _changed_host_key(name)
        return False
    own = paramiko.HostKeys()
    path = known_hosts_path()
    if path.is_file():
        own.load(str(path))
    for kind, key in keys.items():
        own.add(name, kind, key)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    own.save(str(path))
    path.chmod(0o600)
    return True


def exported_host_keys(account: Account, *, jump=False) -> dict[str, str]:
    """The host keys known for an SSH account's machine, or with jump its jump host's (none
    without one), as known_hosts writes them: {type: base64}."""
    _need_paramiko()
    name = _account_host(account, jump)
    return {kind: key.get_base64() for kind, key in _known_host_keys(name).items()} if name else {}


def import_host_keys(account: Account, exported: dict[str, str], *, jump=False) -> bool:
    """Trust host keys from exported_host_keys for an SSH account's machine, or with jump its jump
    host; True when saved."""
    _need_paramiko()
    name = _account_host(account, jump)
    if name is None:
        raise RemoteError(f"{account.id} has no jump host", "invalid")
    keys = {}
    for kind, text in exported.items():
        try:
            keys[kind] = paramiko.PKey.from_type_string(kind, base64.b64decode(text, validate=True))
        except paramiko.pkey.UnknownKeyType:  # Such as DSA, which paramiko 4 no longer reads.
            continue
        except (ValueError, paramiko.SSHException) as error:
            raise RemoteError(f"The exported {kind} host key of {name} is damaged", "invalid") from error
    if not keys:
        raise RemoteError(
            f"No usable host key of {name} was exported. Check its fingerprint, then run: "
            f"compute-runner account add ssh {account.user} --trust-new-host",
            "auth",
        )
    return _remember_host_keys(name, keys)


class SshConnection:
    """The logins to an SSH account's machine, through its jump host when it has one: host-key trust,
    commands and SFTP sessions.

    Both logins are made again when either has dropped. logins counts the times they were made: a
    new login may reach a machine that changed meanwhile (see SshProvider._helper_path).
    """

    def __init__(self, account: Account):
        self.account = account
        self.settings = account.ssh
        self.logins = 0
        self._clients = []  # Logged in: the jump host's client, if any, then the machine's.
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        """The machine's name in known_hosts and in messages: HOST, or [HOST]:PORT."""
        return _host_key_name(self.settings.host, self.settings.port)

    def client(self):
        """The machine's client; both connections are made again when either has dropped."""
        with self._lock:
            if not self._clients or not all(_active(client) for client in self._clients):
                for client in self._clients:
                    client.close()
                self._clients = self._connect(paramiko.RejectPolicy())
                self.logins += 1
            return self._clients[-1]

    def run(self, command, *, timeout=COMMAND_SECONDS) -> tuple[int, str, str]:
        """Run a command line on the machine: (exit status, standard output, standard error)."""
        try:
            _, stdout, stderr = self.client().exec_command(command, timeout=timeout)
            output = stdout.read().decode(errors="replace")
            error = stderr.read().decode(errors="replace")
            code = stdout.channel.recv_exit_status()
        except (paramiko.SSHException, OSError, EOFError, socket.timeout) as error:
            raise RemoteError(f"SSH command on {self.name} failed: {error}") from error
        if code == -1:  # No exit status: the connection dropped, or a signal killed the command.
            raise RemoteError(f"SSH command on {self.name} ended without an exit status")
        return code, output, error

    @contextlib.contextmanager
    def sftp_session(self, action):
        """An SFTP session, closed afterwards; a transport failure becomes "ACTION failed: ..."."""
        sftp = self._sftp()
        try:
            yield sftp
        except TRANSPORT_ERRORS as error:
            raise RemoteError(f"{action} failed: {error}") from error
        finally:
            sftp.close()

    def _sftp(self):
        try:
            return self.client().open_sftp()
        except (paramiko.SSHException, OSError, EOFError) as error:
            raise RemoteError(f"SFTP to {self.name} failed: {error}") from error

    def trust_host(self) -> dict[str, str]:
        """Accept the machine's host key, and its jump host's, where none is known yet.

        Returns their fingerprints: {"host_key": ..., "jump_host_key": ...}, the latter only with a
        jump host. Keys are read without logging in, so no password or key reaches an unverified
        host: the jump host's first, then the machine's through a channel of a login to the jump
        host, whose key is known by then. A key that differs from a known one is refused, as on
        every connection.
        """
        if not self.settings.jump:
            return {"host_key": self._trust(self.settings.host, self.settings.port)}
        user, host, port = self.settings.jump_hop
        found = {"jump_host_key": self._trust(host, port)}
        jump = self._login(paramiko.RejectPolicy(), self._secrets(), user, host, port)
        try:
            found["host_key"] = self._trust(self.settings.host, self.settings.port, via=jump)
        finally:
            jump.close()
        return found

    def _trust(self, host, port, via=None) -> str:
        """Read a host's key without logging in, remember it unless known, and return its fingerprint.

        via is a logged-in jump host client to reach the host through.
        """
        name = _host_key_name(host, port)
        saved = _known_host_keys(name)
        try:
            connection = self._tunnel(via, host, port) if via else socket.create_connection((host, port), 30)
            with contextlib.closing(connection):
                transport = paramiko.Transport(connection)
                try:
                    # Ask for a key type already saved for the host first, as ssh does.
                    options = transport.get_security_options()
                    options.key_types = [
                        *(kind for kind in options.key_types if kind in saved),
                        *(kind for kind in options.key_types if kind not in saved),
                    ]
                    transport.start_client(timeout=30)
                    key = transport.get_remote_server_key()
                finally:
                    transport.close()
        except TRANSPORT_ERRORS as error:
            raise RemoteError(f"Cannot read the host key of {name}: {error}") from error
        _remember_host_keys(name, {key.get_name(): key})
        return key.fingerprint

    def _connect(self, policy) -> list:
        """Log in to the machine, through its jump host when it has one; returns the clients, the
        machine's last.

        The machine's connection runs inside a direct-tcpip channel of the jump host's, so the jump
        host only forwards encrypted bytes. Both logins check host keys with the same policy and
        known hosts, and use the account's key or password, each with its own username.
        """
        secrets = self._secrets()
        hops = [self.settings.jump_hop] if self.settings.jump else []
        clients = []
        try:
            for user, host, port in [*hops, (self.settings.username, self.settings.host, self.settings.port)]:
                sock = self._tunnel(clients[-1], host, port) if clients else None
                clients.append(self._login(policy, secrets, user, host, port, sock))
        except BaseException:
            for client in clients:
                client.close()
            raise
        return clients

    def _secrets(self) -> dict:
        try:
            return login_secrets(self.account)  # {}: ssh-agent and the default keys in ~/.ssh.
        except (OSError, ValueError) as error:  # Messages name the file, never its contents.
            raise RemoteError(
                f"Cannot read the credentials of {self.account.id}: {error}", "auth", definitive=True
            ) from error

    def _login(self, policy, secrets, user, host, port, sock=None):
        """A client logged in to one host; sock, when given, is the channel to reach it through."""
        name = _host_key_name(host, port)
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        if known_hosts_path().is_file():
            client.load_host_keys(str(known_hosts_path()))
        client.set_missing_host_key_policy(policy)
        key, password = secrets.get("key"), secrets.get("password")
        key = str(Path(key).expanduser()) if key else None
        try:
            client.connect(
                host,
                port=port,
                username=user,
                key_filename=key,
                password=password,
                passphrase=secrets.get("passphrase"),
                allow_agent=key is None and password is None,
                look_for_keys=key is None and password is None,
                timeout=30,
                banner_timeout=30,
                auth_timeout=30,
                sock=sock,
            )
        except paramiko.BadHostKeyException as error:
            raise _changed_host_key(name) from error
        except paramiko.AuthenticationException as error:
            raise RemoteError(
                f"SSH login to {user}@{name} was refused; check the key or "
                f"password of {self.account.id} (compute-runner account add, or {credentials_path()})",
                "auth",
                definitive=True,
            ) from error
        except paramiko.SSHException as error:
            if "not found in known_hosts" in str(error):
                raise RemoteError(
                    f"{name} is not a known host. Check its fingerprint, then run: "
                    f"compute-runner account add ssh {self.account.user} --trust-new-host",
                    "auth",
                    definitive=True,
                ) from error
            raise RemoteError(f"SSH to {name} failed: {error}") from error
        except (OSError, EOFError) as error:
            raise RemoteError(f"Cannot reach {name}: {error}") from error
        client.get_transport().set_keepalive(30)
        return client

    def _tunnel(self, jump, host, port):
        """A channel through the logged-in jump host to host:port, to run the next connection in."""
        try:
            transport = jump.get_transport()
            return transport.open_channel("direct-tcpip", (host, port), ("127.0.0.1", 0), timeout=30)
        except TRANSPORT_ERRORS as error:
            name = _host_key_name(host, port)
            raise RemoteError(f"The jump host {self.settings.jump} cannot reach {name}: {error}") from error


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


class SshProvider(Provider):
    # How long a stopped workload may take to exit after SIGTERM before it is killed.
    stop_grace_seconds = 20
    # How often the supervisor samples a run and saves its usage (runtime.INTERVALS when None).
    usage_intervals = None

    def __init__(self, account: Account, state_dir: Path, *, strict=False):
        _need_paramiko()
        super().__init__(account, state_dir, strict=strict)
        self.settings = account.ssh
        self.connection = SshConnection(account)
        self._workdir = None
        self._helper = None  # The helper's path, and the login it was checked on (see _helper_path).

    # Remote helper ----------------------------------------------------------------------------

    @property
    def workdir(self) -> str:
        """The absolute work directory on the machine."""
        if self._workdir is None:
            with self.connection.sftp_session(f"Finding the home folder on {self.connection.name}") as sftp:
                home = sftp.normalize(".")
            self._workdir = posixpath.join(home, self.settings.workdir)
        return self._workdir

    @property
    def _runs(self):
        """The folder of run folders on the machine."""
        return posixpath.join(self.workdir, "runs")

    def _run_dir(self, ref):
        return posixpath.join(self._runs, ref)

    def _bundle_dir(self, digest):
        return posixpath.join(self.workdir, "bundles", digest)

    def _helper_path(self):
        """Upload runtime.py with the helper appended, once per version, and return its path.

        It is checked again after each new login of the connection, which may reach a machine that
        changed meanwhile. After uploading a new version, the versions no process runs are removed,
        as housekeeping that never fails the call it happens in.
        """
        if self._helper is None or self._helper[1] != self.connection.logins:
            code = Path(runtime.__file__).read_text() + "\n" + HELPER.read_text()
            name = f"kgr_helper_{hashlib.sha256(code.encode()).hexdigest()[:16]}.py"
            path = posixpath.join(self.workdir, "lib", name)
            uploaded = False
            with self.connection.sftp_session(f"Uploading the helper to {self.connection.name}") as sftp:
                self._mkdirs(sftp, posixpath.dirname(path))
                try:
                    sftp.stat(path)
                except FileNotFoundError:
                    self._put_bytes(sftp, code.encode(), path)
                    uploaded = True
            self._helper = (path, self.connection.logins)
            if uploaded:
                with contextlib.suppress(RemoteError):
                    self._call("prune_helpers", current=path)
        return self._helper[0]

    def _call(self, command, **arguments):
        helper = self._helper_path()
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
            self._helper = None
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
    def _mkdirs(sftp, path):
        parts, current = path.strip("/").split("/"), ""
        for part in parts:
            current += "/" + part
            try:
                sftp.stat(current)
            except FileNotFoundError:
                sftp.mkdir(current, mode=0o700)

    @staticmethod
    def _put_bytes(sftp, data, path):
        temporary = f"{path}.{time.time_ns()}.part"
        with sftp.open(temporary, "wb") as stream:
            stream.write(data)
        sftp.posix_rename(temporary, path)

    # Provider contract ------------------------------------------------------------------------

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
        target = self._bundle_dir(digest)
        if self._call("bundle_ready", target=posixpath.join(target, "files"))["ready"]:
            return digest
        archive = posixpath.join(target, PAYLOAD)
        self._upload(bundle_payload(self.state_dir, digest), archive, f"Uploading bundle {digest[:12]}")
        self._call("unpack", archive=archive, digest=digest, target=posixpath.join(target, "files"))
        return digest

    def _upload(self, local: Path, remote: str, action: str):
        """Send a file to remote through remote.part, continuing what a dropped connection left there.

        A part is continued only when it is no longer than the file and the file's first bytes have
        its SHA-256: an archive built again may differ byte for byte (own reasoning: bundle.py fixes
        zip timestamps, but compression need not give the same bytes in every build). It is opened
        for writing at its end rather than with SFTP's append flag, which some servers ignore (own
        knowledge). Only a part of the file's full size becomes remote.
        """
        part = remote + ".part"
        size = local.stat().st_size
        found = self._call("part", path=part)
        resume = 0 < found["bytes"] <= size and runtime.file_digest(local, found["bytes"]) == found["sha256"]
        offset = found["bytes"] if resume else 0
        with self.connection.sftp_session(action) as sftp:
            self._mkdirs(sftp, posixpath.dirname(remote))
            with sftp.open(part, "r+b" if resume else "wb") as stream, local.open("rb") as source:
                stream.set_pipelined(True)
                stream.seek(offset)
                source.seek(offset)
                while chunk := source.read(CHUNK):
                    stream.write(chunk)
            if sftp.stat(part).st_size != size:
                raise RemoteError(f"{action} failed: {part} does not have the size of {local.name}")
            sftp.posix_rename(part, remote)

    def resolve_dataset(self, ref):
        """A path on this machine, readable when it exists; pinned as NAME:PATH#FINGERPRINT.

        A path on another machine is not readable here, even if the same path exists.
        """
        machine, path = _location(ref)
        if machine is not None and machine.casefold() != self.account.user.casefold():
            return None
        found = self._call("version", path=path)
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
        for alias in job.spec.dataset_inputs():
            if alias not in inputs:  # Not copied, so a path on this machine.
                inputs[alias] = dict(path=_path(job.upload_refs["input:" + alias]))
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
        run = self._run_dir(attempt.ref)
        folder = self.attempt_folder(job, attempt.number)
        # Until the start command runs, nothing can have launched: failures are definitive.
        try:
            env = {"CUDA_VISIBLE_DEVICES": self._free_gpu() if job.spec.gpu else ""}
            with self.connection.sftp_session("Uploading the launch package") as sftp:
                self._mkdirs(sftp, posixpath.join(run, "working"))
                for path in sorted(folder.iterdir()):
                    if path.is_file():
                        self._put_bytes(sftp, path.read_bytes(), posixpath.join(run, path.name))
        except RemoteError as error:
            raise RemoteError(str(error), error.kind, definitive=True) from error
        self._call("start", run=run, env=env)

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
        unknown = {"name": None, "memory_total": None, "memory_free": None, "foreign": None}
        return [
            {"index": index, **unknown, **listed.get(index, {}), "ours": str(index) in held}
            for index in self.account.gpu_devices
        ]

    def status(self, ref):
        found = self._call("status", run=self._run_dir(ref))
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
        self._call("cancel", run=self._run_dir(ref))
        return False

    def active_runs(self):
        return {ref: run["resource"] for ref, run in self._call("runs", root=self._runs).items()}

    def quota(self):
        """No GPU time limit; GPU slots are the account's gpu_limit."""
        return {"gpu": {"available_seconds": None} if self.account.gpu_limit else None, "refresh_at": None}

    def info(self) -> dict:
        """Python version, home folder, GPUs (names, and each one's use: gpu_use), and whether runs get a
        scope of their own (linger, scope)."""
        return self._call("info", root=self._runs)

    def inventory(self) -> Inventory:
        """The machine's runs, the memory available to new work and the use of the GPUs runs may use,
        in one helper call (D-8); info, which also probes scopes, is for doctor."""
        found = self._call("inventory", root=self._runs)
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
        found = self._call("artifacts", root=self.workdir)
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
        self._call("remove", root=self.workdir, kind=artifact.kind, name=artifact.name)

    def _read(self, ref, *, tail=None):
        with self.connection.sftp_session(f"Reading the log of {ref}") as sftp:
            try:
                with sftp.open(posixpath.join(self._run_dir(ref), "run.log"), "rb") as stream:
                    if tail is not None:
                        size = stream.stat().st_size
                        stream.seek(max(0, size - tail))
                    return stream.read().decode(errors="replace")
            except FileNotFoundError:
                return ""

    def live_log(self, ref):
        return redact_secrets(self._read(ref, tail=LOG_TAIL_BYTES), strict=self.strict)

    def logs(self, ref, *, follow=False):
        if not follow:
            yield redact_secrets(self._read(ref), strict=self.strict)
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
                    yield redact_secrets(text, strict=self.strict)
                if finished:
                    return
                time.sleep(2)

    def _appended(self, sftp, ref, offset) -> bytes:
        """What a run's log gained after offset; nothing before the log exists."""
        try:
            with sftp.open(posixpath.join(self._run_dir(ref), "run.log"), "rb") as stream:
                stream.seek(offset)
                return stream.read()
        except FileNotFoundError:
            return b""

    def download(self, ref, sink):
        """Give sink the log and the outputs it wants; the machine reads only those, once each.

        Files are hashed here as they arrive, and sink.saved gets that SHA-256.
        """
        run = self._run_dir(ref)
        sink.log(self._read(ref))
        listed = self._call("files", root=posixpath.join(run, "working"))["files"]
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

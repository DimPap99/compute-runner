"""Reaching an SSH account's machine: host-key trust, logins (through a jump host when it has one),
commands and SFTP sessions. The SSH adapter (ssh.py) acts on the machine through SshConnection.
"""

from __future__ import annotations

import base64
import contextlib
import socket
import threading
from pathlib import Path

from ..credentials import credentials_path, login_secrets
from ..models import Account
from ..paths import config_path
from . import RemoteError

try:
    import paramiko
except ImportError:  # The ssh extra is optional; Kaggle-only installations do without it.
    paramiko = None

# How a lost connection shows up during SFTP: a transient failure, never a verdict on the job.
TRANSPORT_ERRORS = (OSError, EOFError) + ((paramiko.SSHException,) if paramiko else ())
# Seconds to wait for a host's TCP connection and key exchange, its banner, a login, and a channel
# through the jump host; and between keepalive messages on a logged-in connection.
CONNECT_SECONDS = 30
BANNER_SECONDS = 30
AUTH_SECONDS = 30
CHANNEL_SECONDS = 30
KEEPALIVE_SECONDS = 30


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
    new login may reach a machine that changed meanwhile (see ssh.RemoteHelper.script).
    """

    def __init__(self, account: Account):
        _need_paramiko()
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

    def run(self, command, *, timeout) -> tuple[int, str, str]:
        """Run a command line on the machine, for at most timeout seconds: (exit status, standard
        output, standard error)."""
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
            if via:
                connection = self._tunnel(via, host, port)
            else:
                connection = socket.create_connection((host, port), CONNECT_SECONDS)
            with contextlib.closing(connection):
                transport = paramiko.Transport(connection)
                try:
                    # Ask for a key type already saved for the host first, as ssh does.
                    options = transport.get_security_options()
                    options.key_types = [
                        *(kind for kind in options.key_types if kind in saved),
                        *(kind for kind in options.key_types if kind not in saved),
                    ]
                    transport.start_client(timeout=CONNECT_SECONDS)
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
                timeout=CONNECT_SECONDS,
                banner_timeout=BANNER_SECONDS,
                auth_timeout=AUTH_SECONDS,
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
        client.get_transport().set_keepalive(KEEPALIVE_SECONDS)
        return client

    def _tunnel(self, jump, host, port):
        """A channel through the logged-in jump host to host:port, to run the next connection in."""
        try:
            transport = jump.get_transport()
            return transport.open_channel(
                "direct-tcpip", (host, port), ("127.0.0.1", 0), timeout=CHANNEL_SECONDS
            )
        except TRANSPORT_ERRORS as error:
            name = _host_key_name(host, port)
            raise RemoteError(f"The jump host {self.settings.jump} cannot reach {name}: {error}") from error

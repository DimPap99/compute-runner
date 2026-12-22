"""Throwaway OpenSSH servers in containers, for the real-SSH tests (D-14).

One session-scoped fixture, machines: the first container engine whose `info` answers (docker, then
podman), the image built once from containers/sshd and kept as a cache, a login key made for the
session, and a network of its own with two containers on it: `machine` and `jump`, each published
on 127.0.0.1 at a random port. Only containers on the network can resolve `machine`, so a
connection to machine:22 from here has to go through the jump host. Without a usable engine every
test that uses the fixture skips, and says why.

Imported by the tests that need it, not from conftest, so ordinary runs never look for an engine.
None of this could run where it was written (no engine was usable there); the docker flags were
read from the docker 29.9.2 client's --help, and the rest is listed in the design log (phase 6).
"""

import os
import secrets
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from compute_runner import Account, Client, Config
from compute_runner.credentials import save_secrets
from compute_runner.models import SshSettings

ENGINES = ("docker", "podman")
REMEDY = "join the docker group, or install rootless podman (the owner's decision, D-14)"
IMAGE = "compute-runner-test-sshd:1"
CONTEXT = Path(__file__).with_name("containers") / "sshd"
# Where the image's Python is (the python images install it under /usr/local).
PYTHON = "/usr/local/bin/python3"
USER = "runner"
ENGINE_SECONDS = 10  # An engine whose `info` takes longer is not usable now.
BUILD_SECONDS = 900  # The first build downloads the base image and openssh-server.
COMMAND_SECONDS = 60  # Any other engine command: create, run, port, exec, logs, remove.
BANNER_SECONDS = 60  # Until each sshd greets a connection with its banner.


@dataclass
class Machines:
    """The session's containers: how to reach them, the login key, and the engine to act on them."""

    engine: str
    names: dict  # Container name by role: machine, jump.
    ports: dict  # Host port on 127.0.0.1 by role.
    key: Path

    def run(self, *arguments, timeout=COMMAND_SECONDS) -> str:
        return _run(self.engine, *arguments, timeout=timeout)

    def exec(self, role, *command) -> str:
        """Run a command in a container, as root, and return its output."""
        return self.run("exec", self.names[role], *command)

    def client(self, tmp_path, monkeypatch, *, jump=False) -> Client:
        """A queue of the test's own with one SSH account, ssh:real, on the machine: directly on its
        published port, or with jump at its own address, machine:22, through the jump host. Host
        keys are trusted as --trust-new-host does, into the test's configuration, never the
        owner's known_hosts (HOME is the test's too)."""
        for name, folder in {"HOME": "home", "KGR_CONFIG_DIR": "config", "KGR_STATE_DIR": "state"}.items():
            monkeypatch.setenv(name, str(tmp_path / folder))
        place = dict(host="127.0.0.1", port=self.ports["machine"])
        if jump:
            place = dict(host="machine", port=22, jump=f"{USER}@127.0.0.1:{self.ports['jump']}")
        # Its own work directory, so tests sharing the session's machine do not share bundles or environments.
        settings = SshSettings(
            username=USER, python=PYTHON, workdir=f".compute-runner-{tmp_path.name}", **place
        )
        account = Account(provider="ssh", user="real", ssh=settings)
        save_secrets(account.id, {"key": str(self.key)})
        config = Config(
            accounts=[account],
            state_dir=tmp_path / "state",
            poll_seconds=1,
            retry_seconds=1,
            reconcile_seconds=1,
        )
        client = Client(config=config)
        client.provider(account.id).connection.trust_host()
        return client


def _run(engine, *arguments, timeout=COMMAND_SECONDS, check=True) -> str:
    found = subprocess.run([engine, *arguments], capture_output=True, text=True, timeout=timeout)
    if check and found.returncode != 0:
        raise RuntimeError(
            f"{engine} {' '.join(arguments[:2])} failed: {(found.stderr or found.stdout).strip()}"
        )
    return found.stdout


def engine() -> str:
    """The first installed engine whose daemon answers; skips, naming the remedy, without one."""
    reasons = []
    for name in ENGINES:
        if shutil.which(name) is None:
            reasons.append(f"{name} is not installed")
            continue
        try:
            _run(name, "info", timeout=ENGINE_SECONDS)
            return name
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            reasons.append(str(error).splitlines()[0])
    pytest.skip(f"No usable container engine ({'; '.join(reasons)}): {REMEDY}")


def _image(engine):
    """Build the image unless it is there already."""
    if subprocess.run([engine, "image", "inspect", IMAGE], capture_output=True).returncode != 0:
        _run(engine, "build", "--tag", IMAGE, str(CONTEXT), timeout=BUILD_SECONDS)


def _login_key(folder: Path) -> tuple[Path, str]:
    """A new ed25519 key in OpenSSH format, readable by this user only, and its public line."""
    key = Ed25519PrivateKey.generate()
    path = folder / "id_ed25519"
    path.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.OpenSSH, NoEncryption()))
    path.chmod(0o600)
    return path, key.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()


def _port(engine, name) -> int:
    """The host port a container's port 22 is published on; `port` prints ADDRESS:PORT lines."""
    return int(_run(engine, "port", name, "22/tcp").splitlines()[0].rsplit(":", 1)[1])


def _wait_for_banner(engine, name, port):
    """Wait until the sshd behind port greets with its banner; fail with the container's logs."""
    deadline = time.monotonic() + BANNER_SECONDS
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2) as connection:
                if connection.recv(64).startswith(b"SSH-"):
                    return
        except OSError:  # Not listening yet, or the engine's proxy closed the connection.
            pass
        time.sleep(0.5)
    found = subprocess.run([engine, "logs", name], capture_output=True, text=True, timeout=COMMAND_SECONDS)
    logs = found.stdout + found.stderr  # sshd -e logs to stderr, which `logs` passes on as stderr.
    raise RuntimeError(f"{name} gave no SSH banner within {BANNER_SECONDS} s; its logs:\n{logs}")


@pytest.fixture(scope="session")
def machines(tmp_path_factory):
    found = engine()
    _image(found)
    key, public = _login_key(tmp_path_factory.mktemp("login"))
    session = f"kgr-test-{os.getpid()}-{secrets.token_hex(3)}"
    names = {role: f"{session}-{role}" for role in ("machine", "jump")}
    _run(found, "network", "create", session)
    try:
        for role, name in names.items():
            _run(
                found, "run", "--detach", "--name", name, "--network", session, "--network-alias", role,
                "--publish", "127.0.0.1::22", "--env", f"AUTHORIZED_KEY={public}", IMAGE,
            )  # fmt: skip
        ports = {role: _port(found, name) for role, name in names.items()}
        for role, name in names.items():
            _wait_for_banner(found, name, ports[role])
        yield Machines(found, names, ports, key)
    finally:
        for name in names.values():
            _run(found, "rm", "--force", name, check=False)
        _run(found, "network", "rm", session, check=False)

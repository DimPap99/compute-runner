"""SSH machines for the tests without an SSH server, and helpers the SSH tests share.

LocalSsh keeps everything the adapter does (uploads, the helper, detached supervisors, downloads)
and only replaces its connection: commands run in a shell here and SFTP works on a folder here.
computer switches between computers of their own, for account export and import.

Imported by the tests that need them, as real_ssh.py is; the fixtures are found by pytest under
the names a test module binds them to.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import paramiko
import pytest
from typer.testing import CliRunner

from compute_runner import Account, Client, Config, account_export
from compute_runner.cli import app
from compute_runner.models import SshSettings
from compute_runner.providers.ssh import SshConnection, SshProvider, known_hosts_path

from conftest import FakeProvider, due

# Download states after which a job's outputs are settled.
DONE = {"complete", "error", "disabled"}
# A passphrase for account exports, and the answer to its prompt and confirmation.
PASSPHRASE = "correct horse battery"
TWICE = f"{PASSPHRASE}\n{PASSPHRASE}\n"


class LocalSftp:
    """The SFTP calls the adapter makes, on the local filesystem."""

    def __init__(self, home):
        self.home = home

    def normalize(self, path):
        return str(self.home)

    def stat(self, path):
        return os.stat(path)

    def lstat(self, path):
        return os.lstat(path)

    def mkdir(self, path, mode=0o777):
        os.mkdir(path, mode)

    def open(self, path, mode="r"):
        stream = open(path, mode)
        stream.prefetch = lambda: None
        stream.set_pipelined = lambda pipelined=True: None
        stream.stat = lambda: os.fstat(stream.fileno())
        return stream

    def put(self, local, remote, confirm=True):
        shutil.copyfile(local, remote)

    def get(self, remote, local):
        shutil.copyfile(remote, local)

    def posix_rename(self, source, target):
        os.replace(source, target)

    def listdir_attr(self, path):
        return [
            SimpleNamespace(filename=name, st_mode=os.lstat(os.path.join(path, name)).st_mode)
            for name in sorted(os.listdir(path))
        ]

    def close(self):
        pass


class LocalConnection(SshConnection):
    """A connection to this machine: commands run in a shell here, and SFTP works below home."""

    def __init__(self, account, home):
        super().__init__(account)
        self.home = home

    def run(self, command, *, timeout=600):
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr

    def _sftp(self):
        return LocalSftp(self.home)


class LocalSsh(SshProvider):
    """An SSH account whose machine is this one, with home as its home folder."""

    def __init__(self, account, state_dir, home):
        super().__init__(account, state_dir)
        self.home = home
        self.connection = LocalConnection(account, home)


def ssh_account(**changes):
    settings = SshSettings(host="lab.example", username="me", python=sys.executable)
    return Account(provider="ssh", user="lab", ssh=settings, **changes)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """An SSH account whose machine is a folder here; kaggle:tester is also connected."""
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    config = Config(
        accounts=[ssh_account(gpu_limit=2), Account(user="tester")],
        state_dir=tmp_path / "state",
        poll_seconds=1,
        retry_seconds=1,
        reconcile_seconds=1,
    )
    (tmp_path / "home").mkdir()
    machine = LocalSsh(config.accounts[0], config.state_dir, tmp_path / "home")
    kaggle = FakeProvider(config.state_dir)
    client = Client(config=config, providers={"ssh:lab": machine, "kaggle:tester": kaggle})
    project = tmp_path / "project"
    project.mkdir()
    return SimpleNamespace(client=client, machine=machine, kaggle=kaggle, project=project, tmp=tmp_path)


def settle(client, *job_ids, seconds=60):
    """Run worker cycles until the jobs finish and their downloads end."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        client.worker().tick()
        jobs = [client.get(job_id) for job_id in job_ids]
        if all(job.state == "blocked" or job.terminal and job.download_state in DONE for job in jobs):
            return jobs
        for job_id in job_ids:
            due(client, job_id)
        time.sleep(0.2)
    raise AssertionError([(job.state, job.download_state, job.error) for job in jobs])


def running(client, job_id, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        client.worker().tick()
        if client.get(job_id).state == "running":
            return
        due(client, job_id)
        time.sleep(0.2)
    raise AssertionError(client.get(job_id).state)


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """use(NAME) switches to a computer of its own: home folder, configuration and state."""
    monkeypatch.setattr(account_export, "SCRYPT", dict(n=2**10, r=8, p=1))  # Quick, for tests only.

    def use(name):
        root = tmp_path / name
        monkeypatch.setenv("HOME", str(root / "home"))
        monkeypatch.setenv("KGR_CONFIG_DIR", str(root / "config"))
        monkeypatch.setenv("KGR_STATE_DIR", str(root / "state"))
        return root

    return use


def run(*args, input=None):
    """The JSON answer of a compute-runner command."""
    result = CliRunner().invoke(app, ["--json", *args], input=input)
    if result.exception and not isinstance(result.exception, SystemExit):
        raise result.exception
    return json.loads(result.output.splitlines()[-1])


def trust(path, name, key):
    """Add a host key for name to the known_hosts file at path."""
    known = paramiko.HostKeys()
    if path.is_file():
        known.load(str(path))
    known.add(name, key.get_name(), key)
    path.parent.mkdir(parents=True, exist_ok=True)
    known.save(str(path))


def known_key(name):
    """The host keys the runner's own known_hosts holds for name, by type."""
    return dict(paramiko.HostKeys(str(known_hosts_path())).lookup(name) or {})

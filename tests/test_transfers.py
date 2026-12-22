"""D-11, SSH transfers and remote storage: resumable uploads, archives removed once unpacked,
downloads that read only wanted files, shared environments, helper versions, and a jump host.

The machine is a folder here, as in test_ssh; the jump host is a fake of paramiko's client and
transport, since a real one needs SSH servers (D-14).
"""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import paramiko
import pytest
import test_account_export
import test_ssh
from test_account_export import PASSPHRASE, TWICE, known_key, run, trust
from test_ssh import LocalSftp, LocalSsh, ssh_account
from typer.testing import CliRunner

from compute_runner import Client, JobSpec
from compute_runner.bundle import bundle_payload, snapshot_bundle
from compute_runner.cli import app
from compute_runner.providers import RemoteError, ssh, ssh_remote
from compute_runner.providers.ssh import CHUNK, SshProvider, known_hosts_path
from compute_runner.results import OutputSink

# Their fixtures, found by pytest under these names.
lab, computer = test_ssh.lab, test_account_export.computer

# Incompressible data of a few upload chunks, so an upload cut after the first chunk leaves a part.
PAYLOAD_BYTES = 3 * CHUNK
# How long a fake environment build takes: long enough for a second run to arrive meanwhile.
BUILD_SECONDS = 0.5
# A run's timeout where only a cancel or a short timeout should end it.
RUN_SECONDS = 60
# How long a stopped run's processes get after SIGTERM: short, so a test's stop is quick.
GRACE_SECONDS = 1
# The short timeout, which a held environment lock outlasts.
TIMEOUT_SECONDS = 2
# Within how long a stop must end a run: a few watch ticks (0.5 s each) and the grace period.
STOP_SECONDS = 5
# Last use of an environment: before cleanup's default cutoff of 7 days.
UNUSED_DAYS = 30
# How long a stand-in process lives: longer than its test, which kills it.
PROCESS_SECONDS = 60
SLEEPER = f"import time; time.sleep({PROCESS_SECONDS})"


class CountingSftp(LocalSftp):
    """Records how a bundle's part file is opened and what is written to it, and can drop the
    connection once cut_after bytes have arrived. Records every file opened for reading too."""

    def __init__(self, home, cut_after=None):
        super().__init__(home)
        self.cut_after, self.sent, self.modes, self.read = cut_after, 0, [], []

    def open(self, path, mode="r"):
        stream = super().open(path, mode)
        if "r" in mode and "+" not in mode:
            self.read.append(path)
        if path.endswith(".zip.part"):
            self.modes.append(mode)
            write = stream.write

            def counted(data):
                if self.cut_after is not None and self.sent + len(data) > self.cut_after:
                    raise paramiko.SSHException("Server connection dropped")
                self.sent += len(data)
                return write(data)

            stream.write = counted
        return stream


def with_sftp(machine, sftp):
    machine._sftp = lambda: sftp
    return sftp


@pytest.fixture
def bundle(lab):
    """A saved bundle of incompressible data, and where the machine keeps it."""
    (lab.tmp / "data").mkdir()
    (lab.tmp / "data/weights.bin").write_bytes(os.urandom(PAYLOAD_BYTES))
    state = lab.client.config.state_dir
    found = snapshot_bundle(lab.tmp / "data", ["weights.bin"], state / "bundles", screen=False)
    folder = lab.machine.home / ".compute-runner/bundles" / found["digest"]
    return SimpleNamespace(**found, folder=folder, local=bundle_payload(state, found["digest"]))


def test_d11_an_upload_cut_halfway_resumes_from_its_offset(lab, bundle):
    size = bundle.local.stat().st_size
    with_sftp(lab.machine, CountingSftp(lab.machine.home, cut_after=CHUNK))
    with pytest.raises(RemoteError, match="connection dropped") as dropped:
        lab.machine.ensure_bundle({"digest": bundle.digest})
    assert not dropped.value.definitive  # The worker's transient path retries it.
    assert (bundle.folder / "payload.zip.part").stat().st_size == CHUNK
    again = with_sftp(lab.machine, CountingSftp(lab.machine.home))
    assert lab.machine.ensure_bundle({"digest": bundle.digest}) == bundle.digest
    # Opened at its end without truncating, and only the rest was sent.
    assert again.modes == ["r+b"] and again.sent == size - CHUNK
    assert (bundle.folder / "files/weights.bin").read_bytes() == (lab.tmp / "data/weights.bin").read_bytes()


def test_d11_a_part_of_another_archive_is_not_resumed(lab, bundle):
    size = bundle.local.stat().st_size
    bundle.folder.mkdir(parents=True)
    part = bundle.folder / "payload.zip.part"
    for left in (b"x" * CHUNK, bundle.local.read_bytes() + b"more"):  # Other bytes; longer than the archive.
        part.write_bytes(left)
        assert lab.machine._call("part", path=str(part))["bytes"] == len(left)
        sftp = with_sftp(lab.machine, CountingSftp(lab.machine.home))
        lab.machine._upload(bundle.local, str(bundle.folder / "payload.zip"), "Uploading")
        assert sftp.modes == ["wb"] and sftp.sent == size
        assert (bundle.folder / "payload.zip").read_bytes() == bundle.local.read_bytes()


def test_d11_the_archive_is_removed_once_the_bundle_is_ready(lab, bundle, tmp_path):
    assert lab.machine.ensure_bundle({"digest": bundle.digest}) == bundle.digest
    assert (bundle.folder / "ready").is_file() and (bundle.folder / "files/weights.bin").is_file()
    assert sorted(path.name for path in bundle.folder.iterdir()) == ["files", "ready", "unpack.lock"]
    # A part left beside the archive goes with it; an archive outside the bundle's folder stays.
    folder = tmp_path / "remote/bundles" / bundle.digest
    folder.mkdir(parents=True)
    archive = folder / "payload.zip"
    archive.write_bytes(bundle.local.read_bytes())
    (folder / "payload.zip.part").write_bytes(b"left")
    ssh_remote.unpack(str(archive), bundle.digest, str(folder / "files"))
    assert not archive.exists() and not (folder / "payload.zip.part").exists()
    other = tmp_path / "other/bundles" / bundle.digest
    other.mkdir(parents=True)
    ssh_remote.unpack(str(bundle.local), bundle.digest, str(other / "files"))
    assert (other / "ready").is_file() and bundle.local.is_file()


def test_d11_downloads_read_only_wanted_files_and_hash_them_here(lab):
    working = lab.machine.home / ".compute-runner/runs/kgr-x-a1/working"
    (working / "outputs").mkdir(parents=True)
    (working / "project").mkdir()
    (working / "outputs/model.pt").write_bytes(b"weights")
    (working / "project/train.py").write_text("print(1)\n")  # A project copy the queue holds already.
    (working.parent / "run.log").write_text("done\n")
    listed = lab.machine._call("files", root=str(working))["files"]
    assert {item["name"] for item in listed} == {"outputs/model.pt", "project/train.py"}
    assert all(set(item) == {"name", "bytes", "mtime_ns"} for item in listed)  # Nothing hashed there.
    sftp = with_sftp(lab.machine, CountingSftp(lab.machine.home))
    sink = OutputSink(lab.tmp / "results", skip=lambda name: name.startswith("project/"))
    lab.machine.download("kgr-x-a1", sink)
    assert [Path(path).name for path in sftp.read] == ["run.log", "model.pt"]
    assert sink.receipts == {
        "outputs/model.pt": {"bytes": len(b"weights"), "sha256": hashlib.sha256(b"weights").hexdigest()}
    }


class FakeEnvironment(ssh_remote.Environment):
    """An environment whose interpreter links to this one, built without ensurepip or pip."""

    builds = []
    fail = False

    def _create(self):
        (self.folder / "bin").mkdir(parents=True)
        (self.folder / "bin/python").symlink_to(sys.executable)

    def _install(self):
        FakeEnvironment.builds.append(self.key)
        (self.folder / "installed.txt").write_text(self.requirements.read_text())
        time.sleep(BUILD_SECONDS)
        if FakeEnvironment.fail:
            raise RuntimeError("pip failed")


@pytest.fixture
def fake_environments():
    FakeEnvironment.builds, FakeEnvironment.fail = [], False
    return FakeEnvironment


@pytest.fixture
def quiet_signals(monkeypatch):
    """Supervisors run here, so they leave pytest's signal handlers alone."""
    monkeypatch.setattr(ssh_remote.signal, "signal", lambda *_: None)


def prepared(workdir, name, requirements, **settings):
    """A run folder in workdir whose script records the interpreter it ran with."""
    folder = workdir / "runs" / name
    (folder / "working").mkdir(parents=True)
    (folder / "requirements.txt").write_text(requirements)
    (folder / "work.py").write_text("import sys\nopen('working/python.txt', 'w').write(sys.executable)\n")
    defaults = dict(timeout_seconds=RUN_SECONDS, stop_grace_seconds=GRACE_SECONDS)
    settings = dict(
        kind="script", code_file="work.py", requirements="requirements.txt", **defaults | settings
    )
    (folder / "run.json").write_text(json.dumps(settings))
    return folder


def supervised(folder):
    """Supervise a run to its end, here: its steps are its children, as on a machine."""
    outcome = ssh_remote.Supervisor(folder, {}, False).supervise()
    return SimpleNamespace(
        outcome=outcome, state=json.loads((folder / "state.json").read_text()), folder=folder
    )


def lock_of(workdir, folder):
    """The lock file of a run's environment, which a build holds."""
    (workdir / "envs").mkdir(exist_ok=True)
    key = ssh_remote.Environment(workdir, folder / "requirements.txt").key
    return workdir / "envs" / f"{key}.lock"


def test_d11_runs_with_the_same_requirements_share_one_environment(
    tmp_path, fake_environments, quiet_signals
):
    interpreter_mode = os.stat(sys.executable).st_mode
    texts = {"a": "numpy==2.1.0\n", "b": "numpy==2.1.0\n", "c": "pandas\n"}
    runs = [prepared(tmp_path, name, text) for name, text in texts.items()]
    # Built here, as the helper's environment command builds them: a real build needs ensurepip.
    keys = []
    for folder in runs:
        environment = FakeEnvironment(tmp_path, folder / "requirements.txt")
        environment.interpreter()
        keys.append(environment.key)
    assert keys[0] == keys[1] != keys[2] and fake_environments.builds == [keys[0], keys[2]]
    environment, used = tmp_path / "envs" / keys[0], tmp_path / "envs" / f"{keys[0]}.used"
    os.utime(used, (0, 0))
    # Each run takes the ready environment in a child of its own, and its workload runs with it.
    first, second = (supervised(folder) for folder in runs[:2])
    assert first.outcome["state"] == second.outcome["state"] == "succeeded"
    assert first.state["environment"] == second.state["environment"] == keys[0]
    assert (first.folder / "working/python.txt").read_text() == str(environment / "bin/python")
    assert used.stat().st_mtime > 0 and fake_environments.builds == [keys[0], keys[2]]
    # Ready and read-only; the interpreter it links to is untouched.
    assert (environment / "ready").is_file() and not os.stat(environment).st_mode & 0o222
    assert not os.stat(environment / "installed.txt").st_mode & 0o222
    assert os.stat(sys.executable).st_mode == interpreter_mode


def test_d11_runs_that_start_together_build_their_environment_once(tmp_path, fake_environments):
    (tmp_path / "requirements.txt").write_text("numpy\n")
    found = []

    def use():
        found.append(FakeEnvironment(tmp_path, tmp_path / "requirements.txt").interpreter())

    threads = [threading.Thread(target=use) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(fake_environments.builds) == 1 and len(set(found)) == 1 and len(found) == 2


def test_d11_a_partial_environment_is_built_again_and_a_failed_build_leaves_nothing(
    tmp_path, fake_environments
):
    (tmp_path / "requirements.txt").write_text("numpy\n")
    environment = FakeEnvironment(tmp_path, tmp_path / "requirements.txt")
    (environment.folder / "bin").mkdir(parents=True)  # A build that stopped before it was ready.
    (environment.folder / "bin/half-installed").write_text("")
    environment.interpreter()
    assert not (environment.folder / "bin/half-installed").exists()
    assert (environment.folder / "ready").is_file()
    (tmp_path / "requirements.txt").write_text("pandas\n")
    FakeEnvironment.fail = True
    failing = FakeEnvironment(tmp_path, tmp_path / "requirements.txt")
    with pytest.raises(RuntimeError, match="pip failed"):
        failing.interpreter()
    assert not failing.folder.exists()


def test_d11_a_run_whose_environment_step_fails_ends_with_cause_setup(tmp_path, quiet_signals):
    folder = prepared(tmp_path, "a", "numpy\n")
    (tmp_path / "envs").write_text("")  # A file where the environments' folder belongs.
    failed = supervised(folder)
    assert failed.outcome["state"] == "failed" and failed.outcome["cause"] == "setup"
    assert "Preparing the run's environment failed" in failed.outcome["error"]
    assert failed.outcome["exit_code"] is None and not (folder / "working/python.txt").exists()


def test_d11_a_cancel_stops_a_run_whose_environment_is_being_built(tmp_path, quiet_signals):
    folder = prepared(tmp_path, "a", "numpy\n")
    found = {}
    with open(lock_of(tmp_path, folder), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # Another run's build: this run's step waits for it.
        thread = threading.Thread(target=lambda: found.update(result=supervised(folder)))
        thread.start()
        marker = waited(lambda: (ssh_remote._read_json(folder / "state.json") or {}).get("marker"))
        waited(lambda: ssh_remote._members(marker, None))  # The step is a process of the run.
        (folder / "cancel").touch()
        cancelled = time.monotonic()
        thread.join(STOP_SECONDS)
        assert not thread.is_alive() and time.monotonic() - cancelled < STOP_SECONDS
    outcome = found["result"].outcome
    assert outcome["state"] == "cancelled" and outcome["cause"] == "cancelled"
    assert not ssh_remote._members(marker, None) and not (folder / "working/python.txt").exists()


def test_d11_the_timeout_covers_the_wait_for_the_environment(tmp_path, quiet_signals):
    folder = prepared(tmp_path, "a", "numpy\n", timeout_seconds=TIMEOUT_SECONDS)
    with open(lock_of(tmp_path, folder), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        found = supervised(folder)
        assert TIMEOUT_SECONDS <= time.monotonic() - started < TIMEOUT_SECONDS + STOP_SECONDS
    assert found.outcome["state"] == "failed" and found.outcome["cause"] == "timeout"
    assert found.outcome["error"] == f"Timed out after {TIMEOUT_SECONDS} seconds"
    assert not ssh_remote._members(found.state["marker"], None)


def waited(found, seconds=STOP_SECONDS):
    """found()'s first true value, asked until seconds pass."""
    deadline = time.monotonic() + seconds
    while not (value := found()) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert value
    return value


def test_d11_old_helper_versions_go_unless_a_process_runs_them(lab):
    lib = lab.machine.home / ".compute-runner/lib"
    lib.mkdir(parents=True)
    unused, running = lib / "kgr_helper_0000000000000000.py", lib / "kgr_helper_1111111111111111.py"
    for path in (unused, running):
        path.write_text("")
    # A supervisor of an older version runs its helper file for as long as its run lasts.
    process = subprocess.Popen([sys.executable, "-c", SLEEPER, str(running)])
    try:
        lab.machine.info()  # The first call uploads this version and prunes the others.
        assert not unused.exists() and running.exists() and lab.machine._helper_path().startswith(str(lib))
    finally:
        process.kill()
        process.wait()
    # Another runner, whose version was pruned meanwhile, uploads it again after one passing failure.
    other = LocalSsh(lab.machine.account, lab.client.config.state_dir)
    other.home = lab.machine.home
    other.info()
    Path(other._helper_path()).unlink()
    with pytest.raises(RemoteError, match="can't open file") as pruned:
        other.info()
    assert not pruned.value.definitive
    assert other.info()["python"]


def test_d11_environments_are_cleaned_up_once_unused_but_never_while_a_run_uses_them(lab):
    envs = lab.machine.home / ".compute-runner/envs"
    (envs / "0123456789abcdef/bin").mkdir(parents=True)
    (envs / "0123456789abcdef/ready").write_text("")
    ssh_remote._read_only(envs / "0123456789abcdef")
    long_ago = time.time() - UNUSED_DAYS * 86400
    (envs / "0123456789abcdef.used").touch()
    os.utime(envs / "0123456789abcdef.used", (long_ago, long_ago))
    [environment] = [item for item in lab.machine.artifacts() if item.kind == "environment"]
    assert (
        environment.name == "0123456789abcdef"
        and environment.modified_at == (envs / "0123456789abcdef.used").stat().st_mtime
    )

    # Kept while a job of this queue is active on the machine: a run starting may be about to use it.
    (lab.project / "t.py").write_text("print(1)\n")
    job = lab.client.submit(JobSpec(source=lab.project, entrypoint="t.py", internet=True), account="ssh:lab")
    lab.client.store.update(job.id, state="running")

    def verdict():
        report = lab.client.cleanup(accounts=["ssh:lab"], local=False)
        return [
            (item["verdict"], item["reason"]) for item in report["items"] if item["kind"] == "environment"
        ]

    assert verdict() == []
    lab.client.store.update(job.id, state="succeeded", finished_at=long_ago, download_state="complete")
    assert verdict() == [("reclaimable", "not used since the cutoff")]

    # The machine refuses while a live supervisor's state.json names it.
    run = lab.machine.home / ".compute-runner/runs/kgr-x-a1"
    run.mkdir(parents=True)
    supervisor = subprocess.Popen([sys.executable, "-c", SLEEPER, "supervise"])
    record = {"state": "running", "pid": supervisor.pid, "environment": "0123456789abcdef"}
    (run / "state.json").write_text(json.dumps(record))
    try:
        with pytest.raises(RemoteError, match="in use by run kgr-x-a1"):
            lab.machine.delete_artifact(environment)
    finally:
        supervisor.kill()
        supervisor.wait()
    lab.client.cleanup(accounts=["ssh:lab"], local=False, delete=True)
    assert sorted(path.name for path in envs.iterdir()) == ["0123456789abcdef.lock"]


# The jump host and the machine behind it, with the keys their fakes present.
JUMP, MACHINE = ("jump.example", 2222), ("lab.example", 22)


class FakeHosts:
    """The servers fake clients and transports reach: each host's key, and every login and channel."""

    def __init__(self):
        self.keys = {JUMP[0]: paramiko.ECDSAKey.generate(), MACHINE[0]: paramiko.ECDSAKey.generate()}
        self.logins, self.channels, self.clients = [], [], []


class FakeConnection:
    """A socket to a host, or a channel to it through a jump host."""

    def __init__(self, host):
        self.host = host

    def close(self):
        pass


class FakeTransport:
    """paramiko's transport over a FakeConnection: the host's key, and channels to other hosts."""

    def __init__(self, hosts, connection):
        self.hosts, self.host, self.active = hosts, connection.host, True

    def get_security_options(self):
        return SimpleNamespace(key_types=["ecdsa-sha2-nistp256"])

    def start_client(self, timeout=None):
        pass

    def get_remote_server_key(self):
        return self.hosts.keys[self.host]

    def close(self):
        pass

    def is_active(self):
        return self.active

    def set_keepalive(self, seconds):
        pass

    def open_channel(self, kind, destination, source, timeout=None):
        self.hosts.channels.append((self.host, kind, destination))
        return FakeConnection(destination[0])


class FakeClient:
    """paramiko's client: it checks the host's key against the known hosts it loaded, as paramiko
    does, and lets the missing-key policy decide for a host it does not know."""

    def __init__(self, hosts):
        self.hosts, self.known, self.closed = hosts, paramiko.HostKeys(), False
        hosts.clients.append(self)

    def load_system_host_keys(self):
        pass

    def load_host_keys(self, path):
        self.known.load(path)

    def set_missing_host_key_policy(self, policy):
        self.policy = policy

    def _log(self, *args):
        pass

    def connect(self, host, port, username, sock=None, **_):
        name, key = ssh._host_key_name(host, port), self.hosts.keys[host]
        known = self.known.lookup(name)
        if known is None:
            self.policy.missing_host_key(self, name, key)  # RejectPolicy refuses.
        elif known.get(key.get_name()) != key:
            raise paramiko.BadHostKeyException(host, key, next(iter(known.values())))
        self.hosts.logins.append((username, host, port, sock and sock.host))
        self.transport = FakeTransport(self.hosts, FakeConnection(host))

    def get_transport(self):
        return self.transport

    def close(self):
        self.closed = True


@pytest.fixture
def hosts(monkeypatch, tmp_path):
    """paramiko's client and transport, faked over FakeHosts; HOME is a folder of the test's own."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    found = FakeHosts()
    monkeypatch.setattr(paramiko, "SSHClient", lambda: FakeClient(found))
    monkeypatch.setattr(paramiko, "Transport", lambda connection: FakeTransport(found, connection))
    monkeypatch.setattr(ssh.socket, "create_connection", lambda address, timeout: FakeConnection(address[0]))
    return found


def jumping(tmp_path, monkeypatch):
    """An SSH account behind the jump host, with its settings beside tmp_path."""
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    account = ssh_account()
    settings = account.ssh.model_copy(update={"jump": "hop@jump.example:2222"})
    return SshProvider(account.model_copy(update={"ssh": settings}), tmp_path / "state")


def test_d11_the_jump_connection_checks_both_host_keys_and_routes_through_a_channel(
    tmp_path, monkeypatch, hosts
):
    machine = jumping(tmp_path, monkeypatch)
    with pytest.raises(RemoteError, match=r"\[jump.example\]:2222 is not a known host"):
        machine._ssh()
    found = machine.trust_host()
    keys = hosts.keys
    assert found == {"jump_host_key": keys[JUMP[0]].fingerprint, "host_key": keys[MACHINE[0]].fingerprint}
    # The machine's key was read through the jump host, which was logged in to; the machine was not.
    assert hosts.logins == [("hop", *JUMP, None)] and hosts.channels == [(JUMP[0], "direct-tcpip", MACHINE)]
    assert set(paramiko.HostKeys(str(known_hosts_path())).keys()) == {"[jump.example]:2222", "lab.example"}

    machine._ssh()
    assert hosts.logins[1:] == [("hop", *JUMP, None), ("me", *MACHINE, MACHINE[0])]
    jump, behind = hosts.clients[-2:]
    # Either connection dropping makes both again.
    jump.transport.active = False
    machine._ssh()
    assert jump.closed and behind.closed and len(hosts.logins) == 5

    # A changed machine key is refused behind the jump host too, and the jump login is closed.
    keys[MACHINE[0]] = paramiko.ECDSAKey.generate()
    with pytest.raises(RemoteError, match="host key of lab.example does not match"):
        jumping(tmp_path, monkeypatch)._ssh()
    assert hosts.clients[-2].closed


def test_d11_jump_through_the_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("KGR_STATE_DIR", str(tmp_path / "state"))
    add = ["--json", "account", "add", "ssh", "lab", "--host", "10.0.0.5", "--login", "me"]
    assert CliRunner().invoke(app, [*add, "--jump", "hop@bastion.example:2222"]).exit_code == 0
    assert Client().config.account("ssh:lab").ssh.jump_hop == ("hop", "bastion.example", 2222)
    bad = CliRunner().invoke(app, [*add, "--jump", "bastion.example"])
    assert bad.exit_code != 0 and "USER@HOST" in str(bad.exception)
    assert (
        CliRunner().invoke(app, ["--json", "account", "add", "ssh", "lab", "--jump", "none"]).exit_code == 0
    )
    assert Client().config.account("ssh:lab").ssh.jump is None


def test_d11_account_export_and_import_keep_the_jump_hosts_keys(computer, tmp_path):
    computer("old")
    machine = ["ssh", "lab", "--host", "lab.example", "--login", "me", "--jump", "hop@jump.example:2222"]
    run("account", "add", *machine, "--enter-password", input="hunter2\n")
    lab_key, jump_key = paramiko.ECDSAKey.generate(), paramiko.ECDSAKey.generate()
    trust(known_hosts_path(), "lab.example", lab_key)
    file = tmp_path / "without.export"
    assert run("account", "export", str(file), input=TWICE)["without_host_keys"] == ["ssh:lab"]
    trust(known_hosts_path(), "[jump.example]:2222", jump_key)
    file = tmp_path / "accounts.export"
    assert "without_host_keys" not in run("account", "export", str(file), input=TWICE)

    computer("new")
    imported = run("account", "import", str(file), input=PASSPHRASE + "\n")
    assert imported["host_keys"] == imported["jump_host_keys"] == {"ssh:lab": "saved"}
    assert known_key("[jump.example]:2222") == {jump_key.get_name(): jump_key}
    assert known_key("lab.example") == {lab_key.get_name(): lab_key}

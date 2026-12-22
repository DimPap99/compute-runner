"""Commands the SSH adapter runs on the machine: python HELPER COMMAND JSON, answering in JSON.

Standard library only (Python 3.9 or newer). The adapter uploads this file appended to
runtime.py, so bundle checks are the runtime's own. Layout under the work directory:

    lib/kgr_helper_VERSION.py      this helper; versions no process runs are pruned (prune_helpers)
    bundles/DIGEST/payload.zip     uploaded bundle (written as payload.zip.part), removed once ready
    bundles/DIGEST/files/          unpacked, verified and read-only; runs read inputs here
    bundles/DIGEST/ready           written once files/ is complete
    envs/KEY/                      a virtual environment runs with the same requirements share
    envs/KEY.lock, envs/KEY.used   its build lock, and its last use as a modification time
    runs/REF/                      one attempt: its launcher, run.json, run.log and state.json
    runs/REF/started               created atomically, so an attempt starts at most once
    runs/REF/working/              the runtime's working folder; outputs are downloaded from it
    runs/REF/working/kgr/          the run's phase marks and usage record (see runtime.Usage)
"""

import contextlib
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Imported on its own, as in tests; on the machine this file follows runtime.py.
if "unpack_bundle" not in globals():
    from compute_runner.runtime import (
        MANIFEST,
        MIB,
        NVIDIA_SMI,
        Usage,
        _install_requirements,
        _number,
        _read,
        _write_json,
        command_output,
        failure_cause,
        file_digest,
        mark_phase,
        own_cgroup,
        read_phases,
        tree_size,
        unpack_bundle,
        workload_started,
    )

STOP_GRACE_SECONDS = 20
# How long start may take between marking a run started and recording its supervisor.
STARTING_SECONDS = 60
# Every process a run starts inherits this variable, so the supervisor can find them all.
MARKER = "KGR_RUN_MARKER"
# Exit status of a command that failed for a passing reason (see __main__).
TRANSIENT_EXIT = 3
# The work directory's folder of shared virtual environments (see Environment).
ENVIRONMENTS = "envs"


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _command_line(pid):
    """A process's arguments, separated by NUL bytes; empty once it is gone."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return b""


def _alive(pid):
    """Whether pid is still a supervisor of this helper, not a reused process ID."""
    return b"supervise" in _command_line(pid)


def _own_processes():
    """This user's process IDs, apart from this process: other users' cannot be stopped."""
    for entry in os.listdir("/proc"):
        if entry.isdigit() and int(entry) != os.getpid():
            try:
                if os.stat(f"/proc/{entry}").st_uid == os.getuid():
                    yield int(entry)
            except OSError:  # Gone meanwhile.
                pass


def _members(marker, group):
    """Live processes of one run: in its process group, or carrying the marker it inherits.

    The marker also finds processes that start a session of their own, such as a notebook's
    kernel. Zombies are left out, since they hold nothing and may never be reaped, and so are
    other users' processes, which this user cannot stop.
    """
    needle = f"{MARKER}={marker}".encode()
    found = []
    for pid in _own_processes():
        try:
            state, _, pgrp = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[:3]
            if state != "Z" and (
                int(pgrp) == group or needle in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            ):
                found.append(pid)
        except (OSError, ValueError):  # Gone meanwhile.
            pass
    return found


def _ready(target):
    return target.with_name("ready")


def unpack(archive, digest, target):
    """Unpack and verify a bundle once, then make it read-only so runs cannot change it.

    A lock makes a second unpack, such as one retried after a timeout, wait for the first.
    """
    target = Path(target)
    # Only a bundle's own folder is ever replaced, so a wrong target cannot remove other files.
    if (target.name, target.parent.name, target.parent.parent.name) != ("files", digest, "bundles"):
        raise ValueError(f"Not a bundle folder for {digest}: {target}")
    with _locked(target.with_name("unpack.lock")):
        if _ready(target).is_file():
            return {"ready": True}
        return _unpack_once(Path(archive), digest, target)


def _unpack_once(archive, digest, target):
    """Unpack into a staging folder, which replaces target once verified; then the archive goes.

    Runs read only files/, so the archive (and any part an upload left) would only take space.
    Only an archive in the bundle's own folder is removed.
    """
    staging = target.with_name(f".{target.name}.{os.getpid()}")
    _remove_tree(staging)
    unpack_bundle(archive, digest, staging)
    with zipfile.ZipFile(archive) as bundle:
        (staging / MANIFEST).write_bytes(bundle.read(MANIFEST))
    _read_only(staging)
    _remove_tree(target)  # Left by an unpack that stopped before marking it ready.
    os.rename(staging, target)
    _ready(target).write_text("")
    if archive.parent == target.parent:
        for leftover in (archive, archive.with_name(archive.name + ".part")):
            leftover.unlink(missing_ok=True)
    return {"ready": True}


@contextlib.contextmanager
def _locked(path):
    """Hold an exclusive lock on the file path, created if missing; other holders wait."""
    with open(path, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _read_only(root):
    """Take the write permission off every file and folder below root, so runs cannot change them.

    Execute bits stay, as an environment's scripts need them. Links are left alone: chmod would
    change what they point to, such as the interpreter a virtual environment links to.
    """
    for current, _dirs, files in os.walk(root):
        for path in [os.path.join(current, name) for name in files] + [current]:
            if not os.path.islink(path):
                os.chmod(path, os.stat(path).st_mode & ~0o222)


def _remove_tree(root):
    """Delete a folder that may be read-only, if it exists."""
    if not os.path.isdir(root) or os.path.islink(root):
        return
    for current, _dirs, _files in os.walk(root):
        os.chmod(current, 0o755)
    shutil.rmtree(root)


def bundle_ready(target):
    return {"ready": _ready(Path(target)).is_file()}


def part(path):
    """The size and SHA-256 of what an interrupted upload left at path; 0 bytes when nothing."""
    path = Path(path)
    if not path.is_file():
        return {"bytes": 0, "sha256": None}
    return {"bytes": path.stat().st_size, "sha256": file_digest(path)}


def start(run, env):
    """Start the attempt's supervisor in its own session, once; it outlives this connection.

    It starts in a scope of its own when the run asks for one and the machine offers it (see
    run_scope), and then lives in it as long as the run, so it can read the scope's counts after
    the workload ends. systemd-run executes the supervisor in its own process.
    """
    run = Path(run)
    try:
        os.mkdir(run / "started")
    except FileExistsError:
        return {"started": False}
    scope = run_scope(_read_json(run / "run.json") or {})
    arguments = json.dumps({"run": str(run), "env": env, "scope": scope is not None})
    with open(run / "run.log", "ab") as log:
        process = subprocess.Popen(
            [*(scope or []), sys.executable, __file__, "supervise", arguments],
            cwd=run,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    # Recorded now, so status and runs() see the run at once. The supervisor writes the same
    # record when it starts; this one never replaces what it wrote, even its final state.
    _write_json(run / "state.json", _running(process.pid, env, scope is not None), replace=False)
    return {"started": True, "pid": process.pid}


def run_scope(settings):
    """The systemd-run command that starts a run in a transient scope with its limits, or None.

    None unless the run asks for a scope, the user's manager lingers (so the scope outlives the
    login that started it) and a probe with the same options succeeds, so that a scope that cannot
    be made never stops a run from starting. OOMPolicy=continue keeps the supervisor running when
    the kernel kills a process of the run; scopes gained the option in systemd 253, so older
    managers are probed without it.
    """
    if not settings.get("scope") or not _lingers():
        return None
    limits = []
    if settings.get("memory_limit"):
        limits += ["-p", f"MemoryMax={settings['memory_limit']}", "-p", "MemorySwapMax=0"]
    if settings.get("core_limit"):
        limits += ["-p", f"CPUQuota={max(1, round(settings['core_limit'] * 100))}%"]
    for policy in (["-p", "OOMPolicy=continue"], []):
        command = ["systemd-run", "--user", "--scope", "--quiet", "--collect", *policy, *limits, "--"]
        if command_output([*command, "true"]) is not None:
            return command
    return None


def _lingers():
    """Whether this user's systemd manager outlives their logins (loginctl enable-linger)."""
    found = command_output(["loginctl", "show-user", str(os.getuid()), "--property=Linger", "--value"])
    return (found or "").strip() == "yes"


def _running(pid, env, scope):
    gpu = env.get("CUDA_VISIBLE_DEVICES")
    return {"state": "running", "pid": pid, "started_at": time.time(), "gpu": gpu, "scope": scope}


def supervise(run, env, scope=False):
    return Supervisor(run, env, scope).supervise()


class Supervisor:
    """Runs one attempt's steps, its environment and then its workload, under one timeout, and
    records how it ended in state.json.

    A stop, from cancel or the timeout, sends SIGTERM to every process of the run and SIGKILL
    after STOP_GRACE_SECONDS; so does a workload that exits and leaves processes behind. The
    result is recorded only once they are all gone, so a GPU stays counted until it is free.
    The cancel file is watched too, so a cancel that arrives before the SIGTERM handler exists
    is not lost. A Usage measures the run all along; in a scope (see start), the scope's cgroup
    is the run's. Measuring never stops supervising: after a failure, which the run's log notes,
    the run goes unmeasured.
    """

    def __init__(self, run, env, scope):
        self.run = Path(run)
        self.root = self.run / "working"  # The runtime's working root: phase marks and usage record.
        self.env = env
        self.scope = scope
        self.settings = json.loads((self.run / "run.json").read_text())
        self.marker = f"{self.run.name}-{os.getpid()}-{time.time_ns()}"
        self.stop_at = None  # When a stop was requested, on the monotonic clock.
        self.child = None
        self.timed_out = False
        self.outcome = {"state": "failed", "exit_code": None, "error": None}
        memory, cores = self.settings.get("memory_limit"), self.settings.get("core_limit")
        self.measuring = True
        self.usage = self._measure(
            lambda: Usage(
                self.root,
                self._processes,
                cgroup=own_cgroup() if scope else None,
                gpus=env.get("CUDA_VISIBLE_DEVICES"),
                limits={"memory_bytes": memory, "cores": cores, "enforced": scope and bool(memory or cores)},
                intervals=self.settings.get("usage_intervals"),
            )
        )

    def supervise(self):
        signal.signal(signal.SIGTERM, self._terminate)
        signal.signal(signal.SIGINT, self._terminate)
        # supervised: from now on SIGTERM stops the run; before, it would kill this process unrecorded.
        # marker: should this process die, status still finds the run's processes (see _lost).
        self.record = {
            **_running(os.getpid(), self.env, self.scope),
            "supervised": True,
            "marker": self.marker,
        }
        _write_json(self.run / "state.json", self.record)
        # One deadline for the whole run: its environment's install, then its workload.
        self.deadline = time.monotonic() + self.settings["timeout_seconds"]
        try:
            self._run_steps()
            self._conclude()
        except Exception as error:  # Recorded rather than lost: nobody is attached to this process.
            self.outcome["error"] = f"{type(error).__name__}: {error}"
        usage = self._measure(lambda: self.usage.finish()) or {
            "workload_started": workload_started(read_phases(self.root))
        }
        self.outcome.update(cause=self._cause(usage), workload_started=usage["workload_started"])
        _write_json(self.run / "state.json", {**self.record, **self.outcome, "finished_at": time.time()})
        return self.outcome

    def _run_steps(self):
        """Run the run's steps, each a child watched until its processes are gone: taking its
        environment when it has requirements (see _environment), then its workload."""
        python = self._environment() if self.settings.get("requirements") else sys.executable
        if python is None or self._cancelled():
            return
        self._step(self._command(python))
        self.outcome["exit_code"] = self.child.returncode

    def _step(self, command):
        """Start a step in a session of its own, carrying the run's marker, and watch it (see _watch)."""
        environment = {**os.environ, **self.env, MARKER: self.marker}
        self.child = subprocess.Popen(command, cwd=self.run, env=environment, start_new_session=True)
        self._watch()

    def _measure(self, step):
        """step(), or None once measuring has failed: a run is never stopped or lost for it."""
        if not self.measuring:
            return None
        try:
            return step()
        except Exception as error:
            print(f"KGR measurement stopped: {type(error).__name__}: {error}", flush=True)
            self.measuring = False
            return None

    def _processes(self):
        """The run's live processes (see _members); none before its first step starts."""
        return _members(self.marker, self.child.pid) if self.child else []

    def _cause(self, usage):
        """Why the run did not succeed (see failure_cause); failing to start its workload is its setup's."""
        if self.outcome["state"] == "succeeded":
            return None
        if self.outcome["state"] == "failed" and self.child is None:
            return "setup"
        return failure_cause(usage, timed_out=self.timed_out, cancelled=self.outcome["state"] == "cancelled")

    def _environment(self):
        """The interpreter of the shared environment of the run's requirements; None when the run
        must end instead.

        A child of the run builds or takes it (the helper's environment command), so the run's
        deadline and a cancel stop it like the workload, and Usage measures it. The run names the
        environment in state.json first, so a cleanup that holds the environment's lock either
        sees the name and keeps it, or removes it before this run takes the lock and builds it again.
        """
        if self._cancelled():
            return None
        mark_phase(self.root, "install")
        workdir, requirements = str(self.run.parent.parent), str(self.run / self.settings["requirements"])
        environment = Environment(workdir, requirements)
        self.record["environment"] = environment.key
        _write_json(self.run / "state.json", self.record)
        arguments = json.dumps({"workdir": workdir, "requirements": requirements})
        self._step([sys.executable, __file__, "environment", arguments])
        if self.child.returncode == 0:
            return environment.python
        if self.outcome["error"] is None and not self._cancelled():
            status = self.child.returncode
            self.outcome["error"] = f"Preparing the run's environment failed (exit status {status})"
        return None

    def _command(self, python):
        code = self.settings["code_file"]
        if self.settings["kind"] != "notebook":
            return [python, "-u", code]
        output = str(self.root / "notebook.ipynb")
        execute = [python, "-m", "nbconvert", "--to", "notebook", "--execute", code]
        return [*execute, "--output", output, "--ExecutePreprocessor.timeout=-1"]

    def _watch(self):
        """Wait until every process of the step is gone, stopping them once the step must end."""
        grace = self.settings.get("stop_grace_seconds", STOP_GRACE_SECONDS)
        stopping = None  # When SIGTERM went to the run's processes.
        while self.child.poll() is None or self._processes():
            now = time.monotonic()
            if stopping is None and self._must_stop(now):
                stopping = self.stop_at or now
                self._signal_all(signal.SIGTERM)
            elif stopping is not None and now - stopping >= grace:
                self._signal_all(signal.SIGKILL)
            self._measure(lambda: self.usage.tick())
            time.sleep(0.5)

    def _must_stop(self, now):
        """Whether the step ends now: the run was cancelled or timed out, or the step exited."""
        if self.child.returncode is None and now >= self.deadline and not self._cancelled():
            self.timed_out = True
            self.outcome["error"] = f"Timed out after {self.settings['timeout_seconds']} seconds"
        return self._cancelled() or self.outcome["error"] is not None or self.child.returncode is not None

    def _conclude(self):
        if self._cancelled():
            self.outcome["state"] = "cancelled"
        elif self.outcome["error"] is None and self.child.returncode == 0:
            self.outcome["state"] = "succeeded"
        elif self.outcome["error"] is None:
            self.outcome["error"] = f"The workload exited with status {self.child.returncode}"

    def _terminate(self, *_):
        if self.stop_at is None:
            self.stop_at = time.monotonic()
            if self.child is not None:
                self._signal_all(signal.SIGTERM)

    def _cancelled(self):
        if self.stop_at is None and (self.run / "cancel").exists():
            self._terminate()
        return self.stop_at is not None

    def _signal_all(self, sig):
        for pid in self._processes():
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass


class Environment:
    """A virtual environment with one requirements file installed, shared by the runs that need it.

    Its key is the SHA-256 of the requirements file's bytes, the Python version and the real path
    of the interpreter (its first 16 hex digits): system site packages tie an environment to the
    interpreter that made it. It is built once, under a lock, in place, since a virtual environment
    cannot be moved; then marked ready and made read-only, as unpacked bundles are. A folder
    without the mark is what a stopped build left, and is built again. KEY.used, outside the
    read-only folder, records each use as its modification time, for cleanup (see artifacts).
    """

    def __init__(self, workdir, requirements):
        self.requirements = Path(requirements)
        digest = hashlib.sha256(self.requirements.read_bytes())
        digest.update(f"\0{platform.python_version()}\0{os.path.realpath(sys.executable)}".encode())
        self.key = digest.hexdigest()[:16]
        self.folder = Path(workdir) / ENVIRONMENTS / self.key
        self.python = str(self.folder / "bin" / "python")

    def interpreter(self):
        """The environment's Python, built first unless it is ready; each call counts as a use.

        A build killed midway leaves no ready mark, so the next use builds again; its lock goes
        with its process.
        """
        self.folder.parent.mkdir(exist_ok=True)
        with _locked(self.folder.with_name(self.key + ".lock")):
            if not (self.folder / "ready").is_file():
                self._build()
            self.folder.with_name(self.key + ".used").touch()
        return self.python

    def _build(self):
        """Build from nothing; a failed build leaves no folder behind."""
        _remove_tree(self.folder)
        try:
            self._create()
            self._install()
            (self.folder / "ready").write_text("")
            _read_only(self.folder)
        except BaseException:
            _remove_tree(self.folder)
            raise

    def _create(self):
        """An empty environment that still sees the packages installed on the machine."""
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(self.folder)], check=True)

    def _install(self):
        _install_requirements(self.requirements, python=self.python)


def environment(workdir, requirements):
    """Build the shared environment of a requirements file unless it is ready, and take it: a step
    of a supervised run (see Supervisor._environment), whose output is the run's log."""
    return {"python": Environment(workdir, requirements).interpreter()}


def status(run):
    """The run's state, and for an ended run why (cause) and whether its workload started.

    A run whose supervisor never started or died without recording a result is lost; whether
    its workload started then comes from its phase marks (see _lost).
    """
    run = Path(run)
    if not run.is_dir():
        return {"missing": True}
    record = _read_json(run / "state.json")
    if record is None:
        if not (run / "started").is_dir():
            return {"state": "staged"}
        if time.time() - (run / "started").stat().st_mtime > STARTING_SECONDS:
            return _lost(run, "The run's supervisor never started (its start was interrupted)")
        return {"state": "queued"}
    if record["state"] == "running" and not _alive(record["pid"]):
        # The supervisor may have recorded its result and exited since the first read.
        record = _read_json(run / "state.json") or record
        if record["state"] == "running":
            return _lost(
                run,
                "The run stopped without recording a result (was the machine restarted?)",
                record.get("marker"),
            )
    return {
        "state": record["state"],
        "error": record.get("error"),
        "cause": record.get("cause"),
        "workload_started": record.get("workload_started"),
    }


def _lost(run, error, marker=None):
    """A lost run's status. Its workload provably never started only when its phase marks say so
    and none of its processes is left: a supervisor that died alone leaves its run going,
    unwatched, and it could still start the workload. Then whether it started is unknown (None).
    """
    started = workload_started(read_phases(run / "working"))
    if not started and marker and _members(marker, None):
        started = None
    return {"state": "failed", "error": error, "cause": "lost", "workload_started": started}


def cancel(run):
    """Ask the supervisor to stop the workload; one that has not started yet stops at once.

    A supervisor still starting up sees the cancel file before it starts the workload.
    """
    run = Path(run)
    (run / "cancel").touch()
    record = _read_json(run / "state.json")
    if record and record["state"] == "running" and record.get("supervised") and _alive(record["pid"]):
        try:
            os.kill(record["pid"], signal.SIGTERM)
            return {"signalled": True}
        except ProcessLookupError:  # It finished in the meantime.
            pass
    return {"signalled": False}


def runs(root):
    """Attempts that hold resources: {ref: {"resource": cpu|gpu, "gpu": device or None, "marker": ...}}.

    A run counts while its supervisor is alive; start records it before returning. marker is what
    the run's processes carry (see Supervisor), None until its supervisor has started.
    """
    found = {}
    for run, record in _live_runs(root):
        settings = _read_json(run / "run.json") or {}
        found[run.name] = {
            "resource": "gpu" if settings.get("gpu") else "cpu",
            "gpu": record.get("gpu"),
            "marker": record.get("marker"),
        }
    return found


def inventory(root):
    """What the worker reads at each discovery, in one command (D-8): the live runs below root (see
    runs), the memory available to new work, and each GPU's use (see gpu_use)."""
    found = runs(root)
    return {"runs": found, "memory_available": _memory_available(), "gpus": gpu_use(found)}


def _memory_available():
    """MemAvailable from /proc/meminfo, in bytes: the kernel's estimate of what new work can use
    without swapping, reclaimable page cache included (own knowledge); None when unreadable."""
    found = re.search(r"^MemAvailable:\s+(\d+) kB", _read("/proc/meminfo"), re.M)
    return int(found[1]) * 1024 if found else None


def gpu_use(live):
    """Each GPU nvidia-smi lists: index, name, memory_total and memory_free in bytes, and foreign.

    foreign counts the GPU's compute processes that belong to none of the live runs (see runs): those
    whose environment cannot be read (another user's) or carries none of the runs' markers (the
    user's own work outside the runner, a run whose supervisor died, or another work directory's).
    A process that ended since nvidia-smi listed it counts until the next reading. foreign is None
    on every GPU when the processes cannot be listed: unknown. Without nvidia-smi there are no GPUs.

    The query fields are not verified on a real nvidia-smi (the build machine has none). NVIDIA's
    documentation names --query-gpu=uuid and --query-compute-apps, but not the latter's fields
    gpu_uuid and pid. So rows that do not parse are skipped, memory that is not a number is None,
    and a process without a readable ID counts as foreign.
    """
    listed = command_output([*NVIDIA_SMI, "--query-gpu=index,uuid,name,memory.total,memory.free"], 10)
    found = {}  # By UUID, which the compute-apps query names.
    for line in (listed or "").splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 5 and fields[0].isdigit():  # A name may hold commas.
            total, free = (_number(value) for value in fields[-2:])
            found[fields[1]] = {
                "index": int(fields[0]),
                "name": ", ".join(fields[2:-2]),
                "memory_total": None if total is None else int(total * MIB),
                "memory_free": None if free is None else int(free * MIB),
                "foreign": 0,
            }
    apps = command_output([*NVIDIA_SMI, "--query-compute-apps=gpu_uuid,pid"], 10) if found else ""
    markers = {f"{MARKER}={run['marker']}".encode() for run in live.values() if run.get("marker")}
    for line in (apps or "").splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 2 and fields[0] in found and not markers & _environment(fields[1]):
            found[fields[0]]["foreign"] += 1
    if apps is None:
        for gpu in found.values():
            gpu["foreign"] = None
    return list(found.values())


def _environment(pid):
    """A process's environment entries, such as b"NAME=value"; none when it cannot be read."""
    try:
        return set(Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0"))
    except (OSError, ValueError):
        return set()


def _live_runs(root):
    """(folder, state.json record) of each run below root whose supervisor is alive."""
    for run in Path(root).iterdir() if Path(root).is_dir() else []:
        record = _read_json(run / "state.json")
        if record is not None and record["state"] == "running" and _alive(record["pid"]):
            yield run, record


def files(root):
    """Regular files below root with their size and modification time; symbolic links are left out.

    Not their SHA-256: the adapter hashes only the files it downloads, as they arrive, and checks
    size and time again before keeping one, so files it skips, such as project copies, are not read.
    """
    root = Path(root)
    found = []
    for current, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if not os.path.islink(os.path.join(current, name))]
        for name in names:
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            name = path.relative_to(root).as_posix()
            found.append({"name": name, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns})
    return {"files": found}


def version(path):
    """Whether path exists, and a fingerprint of its files' names, sizes and modification times.

    Folders on a machine change in place; the fingerprint pins what a copy was made from. Links
    count as what they point to, as a copy follows them; broken links are left out, as a copy
    leaves them out.
    """
    if not os.path.exists(path):
        return {"exists": False}
    digest = hashlib.sha256()
    entries = [(path, os.stat(path))] if os.path.isfile(path) else []
    for current, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            try:
                entries.append((os.path.join(current, name), os.stat(os.path.join(current, name))))
            except FileNotFoundError:
                pass
    for name, found in entries:
        digest.update(f"{os.path.relpath(name, path)}\0{found.st_size}\0{found.st_mtime_ns}\n".encode())
    return {"exists": True, "version": digest.hexdigest()[:16]}


# The work directory's folders a cleanup may list and remove, by artifact kind.
ARTIFACT_FOLDERS = {"run": "runs", "bundle": "bundles", "environment": ENVIRONMENTS}


def artifacts(root):
    """Run folders, bundles and environments in the work directory, by kind, with their size and
    latest change; an environment's is its last use (see Environment)."""
    found = {}
    for kind, folder in ARTIFACT_FOLDERS.items():
        parent = Path(root) / folder
        entries = sorted(parent.iterdir()) if parent.is_dir() else []
        found[kind] = [
            _measure(path, kind) for path in entries if path.is_dir() and not path.name.startswith(".")
        ]
    return found


def _measure(path, kind):
    size, latest = tree_size(path)
    used = path.with_name(path.name + ".used")
    if kind == "environment" and used.is_file():
        latest = used.stat().st_mtime
    return {"name": path.name, "bytes": size, "modified_at": latest}


def remove(root, kind, name):
    """Delete one run folder, bundle or environment, and nothing else; one in use is refused."""
    if not name or name.startswith(".") or "/" in name or kind not in ARTIFACT_FOLDERS:
        raise ValueError(f"Not a {kind} of this runner: {name}")
    target = Path(root) / ARTIFACT_FOLDERS[kind] / name
    if target.is_symlink() or not target.is_dir():
        return {"removed": False}
    if kind == "environment":
        return _remove_environment(Path(root), target)
    record = _read_json(target / "state.json") if kind == "run" else None
    if record and record["state"] == "running" and _alive(record["pid"]):
        raise ValueError(f"Run {name} is still running")
    _remove_tree(target)
    return {"removed": True}


def _remove_environment(root, folder):
    """Delete an environment that no live supervisor uses (its state.json names it).

    Under the environment's lock, so no run builds or takes it meanwhile. The lock file stays: a
    run already waiting on it would otherwise get a lock that a new lock file no longer guards.
    """
    with _locked(folder.with_name(folder.name + ".lock")):
        live = _live_runs(root / "runs")
        if users := [run.name for run, record in live if record.get("environment") == folder.name]:
            raise ValueError(f"Environment {folder.name} is in use by run {users[0]}")
        _remove_tree(folder)
        folder.with_name(folder.name + ".used").unlink(missing_ok=True)
    return {"removed": True}


def prune_helpers(current):
    """Remove the helper versions beside current that no process of this user runs.

    A supervisor runs the helper file it started from for as long as its run lasts, so that
    version stays until a later upload of a new version finds it unused.
    """
    current = Path(current)
    running = [_command_line(pid) for pid in _own_processes()]
    removed = []
    for path in sorted(current.parent.glob("kgr_helper_*.py")):
        if path != current and not any(path.name.encode() in line for line in running):
            path.unlink(missing_ok=True)
            removed.append(path.name)
    return {"removed": removed}


def info(root):
    """Facts the adapter and doctor report: Python version, home folder, GPUs (their names, and each
    one's use beside the live runs below root: see gpu_use), linger and scope.

    scope says whether runs can have a scope of their own (see run_scope).
    """
    gpus = gpu_use(runs(root))
    return {
        "python": ".".join(map(str, sys.version_info[:3])),
        "home": str(Path.home()),
        "gpus": [gpu["name"] for gpu in gpus],
        "gpu_use": gpus,
        "linger": _lingers(),
        "scope": run_scope({"scope": True}) is not None,
    }


COMMANDS = {
    "unpack": unpack,
    "bundle_ready": bundle_ready,
    "part": part,
    "prune_helpers": prune_helpers,
    "start": start,
    "supervise": supervise,
    "environment": environment,
    "status": status,
    "cancel": cancel,
    "runs": runs,
    "inventory": inventory,
    "files": files,
    "version": version,
    "info": info,
    "artifacts": artifacts,
    "remove": remove,
}

if __name__ == "__main__":
    try:
        result = COMMANDS[sys.argv[1]](**json.loads(sys.argv[2] if len(sys.argv) > 2 else "{}"))
    except OSError as error:  # Such as a full disk: the command may succeed later. Others are verdicts.
        if isinstance(error, (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError)):
            raise
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(TRANSIENT_EXIT)
    if sys.argv[1] not in {"supervise", "environment"}:  # Their output is the run's log.
        print(json.dumps(result))

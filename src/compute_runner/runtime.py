"""Standard-library-only bootstrap copied into every workload's launch package.

Runs on the provider's machine (Python 3.9 or newer). Paths in its configuration may be relative
to the directory it starts in.
"""

import atexit
import base64
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

MANIFEST = "kgr-manifest.json"
# What a run records about itself, relative to the runtime's working root. A plain folder name:
# whether Kaggle keeps hidden folders among a run's outputs is not known.
USAGE_FOLDER = "kgr"
USAGE_FILE = USAGE_FOLDER + "/usage.json"
PHASES_FILE = USAGE_FOLDER + "/phases"
# How often Usage samples the run's processes and GPUs and rewrites its file, in seconds; a run's
# settings may shorten them (tests do). Its series is halved whenever it passes SERIES_POINTS.
INTERVALS = {"process": 5, "gpu": 15, "save": 30}
SERIES_POINTS = 720
# How often a run that measures itself (on Kaggle, without a supervisor) ticks its Usage, in seconds.
SELF_TICK_SECONDS = 1
CGROUP_ROOT = Path("/sys/fs/cgroup")
NO_LIMITS = {"memory_bytes": None, "cores": None, "enforced": False}
NVIDIA_SMI = ["nvidia-smi", "--format=csv,noheader,nounits"]
# How long one nvidia-smi query may take, in seconds; a query that takes longer counts as failed.
NVIDIA_SMI_SECONDS = 10
MIB = 1024 * 1024


def failure_cause(usage, *, timed_out=False, cancelled=False):
    """Why a run that did not succeed ended, from its usage record (see Usage); one rule everywhere."""
    if cancelled:
        return "cancelled"
    if timed_out:
        return "timeout"
    if usage.get("oom_kills"):
        return "out_of_memory"
    return "workload" if usage.get("workload_started") else "setup"


def mark_phase(root, name):
    """Note that a phase of the run starts now: install, restore or workload (see Usage).

    One appended line, so the supervisor and the runtime can both mark phases of one run. The
    monotonic clock is the same in every process of a machine.
    """
    (Path(root) / USAGE_FOLDER).mkdir(parents=True, exist_ok=True)
    with open(Path(root) / PHASES_FILE, "a") as stream:
        stream.write(f"{name} {time.monotonic()}\n")


def read_phases(root):
    """A run's phase marks as (name, monotonic seconds), in order; a line counts once it is whole."""
    marks = [line.partition(" ") for line in _read(Path(root) / PHASES_FILE).split("\n")[:-1]]
    return [(name, float(at)) for name, _, at in marks if re.fullmatch(r"\d+(\.\d+)?", at)]


def workload_started(marks):
    """Whether a run's workload started, from its phase marks: the evidence D-10 relaunches on."""
    return any(name == "workload" for name, _ in marks)


def phase_seconds(marks, started, ended):
    """Seconds per phase: each mark lasts until the next one or the end; "start" precedes the first."""
    totals = {"start": (marks[0][1] if marks else ended) - started}
    for index, (name, at) in enumerate(marks):
        until = marks[index + 1][1] if index + 1 < len(marks) else ended
        totals[name] = totals.get(name, 0) + until - at
    return {name: round(seconds, 3) for name, seconds in totals.items()}


def downsample(series):
    """Halve a series by merging neighbours: the later time, the mean cores, the peak memories.

    A point's cores are the mean since the point before it, so a merge weighs them by their spans.
    """
    merged, before = [], 0.0
    for index in range(1, len(series), 2):
        first, second = series[index - 1], series[index]
        span = second[0] - before
        cores = (first[1] * (first[0] - before) + second[1] * (second[0] - first[0])) / span if span else 0
        merged.append([second[0], round(cores, 3), max(first[2], second[2]), max(first[3], second[3])])
        before = second[0]
    return merged + series[2 * len(merged) :]


def own_cgroup():
    """This process's cgroup-v2 folder, from /proc/self/cgroup; None on other hierarchies."""
    text = _read("/proc/self/cgroup")
    if not text.startswith("0::") or text.count("\n") != 1:  # cgroup v1, or v1 and v2 mixed.
        return None
    return CGROUP_ROOT / text[3:].strip().lstrip("/")


def command_output(command, timeout=30):
    """A command's standard output, or None when it cannot run or fails."""
    try:
        found = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout if found.returncode == 0 else None


def read_json(path, default=None):
    """A JSON file's value, or default when the file is missing or does not parse."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _write_json(path, value, *, replace=True):
    """Write path atomically; with replace=False, only if it does not exist yet."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value))
    if replace:
        os.replace(temporary, path)
        return
    try:
        os.link(temporary, path)
    except FileExistsError:
        pass
    finally:
        temporary.unlink()


def _read(path):
    """A file's text; "" when it cannot be read (gone, or another user's)."""
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _count(path):
    """The number a file such as memory.peak holds; None if unreadable or "max" (no limit)."""
    text = _read(path).strip()
    return int(text) if text.isdigit() else None


def _keyed(path, key):
    """The number after key in a flat keyed file such as cpu.stat; None if unreadable."""
    for line in _read(path).splitlines():
        name, _, value = line.partition(" ")
        if name == key and value.strip().isdigit():
            return int(value)
    return None


def _number(text):
    try:
        return float(text)
    except ValueError:  # Such as nvidia-smi's "[N/A]".
        return None


def nvidia_smi(query, fields):
    """The rows nvidia-smi gives for --query-QUERY=FIELDS (query: gpu or compute-apps), each a list of
    the fields' texts; None when nvidia-smi cannot run, fails or takes too long.

    A GPU's name may hold commas (own knowledge), and nvidia-smi does not quote it, so a row with more
    fields than asked has its name put back together. Other rows of another width are skipped.
    """
    found = command_output([*NVIDIA_SMI, f"--query-{query}={','.join(fields)}"], NVIDIA_SMI_SECONDS)
    if found is None:
        return None
    rows = []
    for line in found.splitlines():
        row = [field.strip() for field in line.split(",")]
        extra = len(row) - len(fields)
        if extra > 0 and "name" in fields:
            at = fields.index("name")
            row[at : at + extra + 1] = [", ".join(row[at : at + extra + 1])]
        if len(row) == len(fields):
            rows.append(row)
    return rows


def _proc_stat(pid):
    """The fields of /proc/PID/stat after the command name, from the state on; [] once the process is
    gone. The name may hold spaces and parentheses, so it ends at the last ")"."""
    head, _, fields = _read(f"/proc/{pid}/stat").rpartition(")")
    return fields.split() if head else []


def _environ(pid):
    """A process's environment entries, such as b"NAME=value"; none when it cannot be read (gone,
    another user's, or pid is no process ID)."""
    try:
        return set(Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0"))
    except (OSError, ValueError):
        return set()


def _meminfo(key):
    """A field of /proc/meminfo, such as MemTotal, in bytes; None when unreadable."""
    found = re.search(rf"^{key}:\s+(\d+) kB", _read("/proc/meminfo"), re.M)
    return int(found[1]) * 1024 if found else None


def _process_ids(*, own=False):
    """The IDs of the machine's processes; with own, only this user's, apart from this process (another
    user's process cannot be stopped)."""
    found = [int(entry) for entry in os.listdir("/proc") if entry.isdigit()]
    if own:
        found = [pid for pid in found if pid != os.getpid() and _owner(pid) == os.getuid()]
    return found


def _owner(pid):
    """The user ID a process runs as; None once it is gone."""
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def _process(pid):
    """(memory bytes, start time, CPU seconds) of a process; None once it is gone.

    Memory is its proportional share (Pss), or its resident size where smaps_rollup is missing.
    """
    fields = _proc_stat(pid)
    try:
        pss = re.search(r"^Pss:\s+(\d+)", _read(f"/proc/{pid}/smaps_rollup"), re.M)
        if pss:
            memory = int(pss[1]) * 1024
        else:
            memory = int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return memory, fields[19], (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def _machine(cgroup):
    """What a run can use: CPU model, cores and memory (within its cgroup's limits), Python version."""
    model = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.M)
    cores, memory = len(os.sched_getaffinity(0)), _meminfo("MemTotal")
    if cgroup is not None:
        quota = _read(cgroup / "cpu.max").split()
        if len(quota) == 2 and quota[0].isdigit() and quota[1].isdigit():
            cores = min(cores, int(quota[0]) / int(quota[1]))
        memory = min(filter(None, [memory, _count(cgroup / "memory.max")]), default=None)
    python = platform.python_version()
    return {"cpu_model": model and model[1].strip(), "cores": cores, "memory_bytes": memory, "python": python}


class Usage:
    """Measures one run on the machine that runs it and keeps kgr/usage.json up to date (D-3).

    members returns the run's process IDs. Memory is the sampled sum of their Pss: a cgroup's own
    peak also charges the page cache of files the run read, so it is kept apart. With the run's
    cgroup folder, CPU time and OOM kills are the kernel's exact counts; without, CPU time adds up
    what each process was last seen using, or what reaped children used if that is more. dedicated:
    the machine is the run's alone (Kaggle), so this process and whole GPUs count as the run's;
    otherwise only the run's own processes on the GPUs that gpus (CUDA_VISIBLE_DEVICES) names count.
    """

    def __init__(
        self, root, members, *, cgroup=None, dedicated=False, gpus=None, limits=None, intervals=None
    ):
        self.root, self.members, self.dedicated = Path(root), members, dedicated
        self.cgroup = cgroup if cgroup and _keyed(cgroup / "cpu.stat", "usage_usec") is not None else None
        self.devices = None if gpus is None else [name.strip() for name in gpus.split(",") if name.strip()]
        self.limits, self.machine = limits or NO_LIMITS, _machine(self.cgroup)
        self.intervals = {**INTERVALS, **(intervals or {})}
        self.seen = {}  # CPU seconds each process was last seen using, by (pid, start time).
        self.gpus = {}  # By index: name, peak memory, and the sum and count of utilisation samples.
        self.series, self.peak_cores, self.memory_peak, self.gpu_memory = [], 0.0, 0, 0
        self.final, self.lock = None, threading.Lock()
        (self.root / USAGE_FOLDER).mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.due = dict.fromkeys(self.intervals, self.started)
        # What the run's processes used before it started, such as a notebook kernel's start, is not its.
        self.baseline = self._measure()[1]
        self.last = (self.started, self.baseline)  # Time and CPU seconds of the latest sample.

    def tick(self):
        """Sample and save whatever is due; call it often (the supervisor does every 0.5 s)."""
        with self.lock:
            if self.final:
                return
            now = time.monotonic()
            if self.devices != [] and self._due("gpu", now):
                self._sample_gpus()
            if self._due("process", now):
                self._sample(now)
            if self._due("save", now):
                self._save(now)

    def finish(self):
        """Take a last sample and save the final record, and return it; later calls return it again."""
        with self.lock:
            if not self.final:
                now = time.monotonic()
                self._sample(now)
                self.final = self._save(now, final=True)
            return self.final

    def _due(self, kind, now):
        if now < self.due[kind]:
            return False
        self.due[kind] = now + self.intervals[kind]
        return True

    def _measure(self):
        """(memory, CPU seconds) of the run now; notes each process's CPU time for _cpu."""
        memory = 0
        for pid in self.members():
            found = _process(pid)
            if found:
                memory += found[0]
                self.seen[pid, found[1]] = found[2]
        return memory, self._cpu()

    def _cpu(self):
        times = os.times()
        own = times.user + times.system  # This process: the supervisor, or on Kaggle part of the run.
        if self.cgroup is not None:
            used = (_keyed(self.cgroup / "cpu.stat", "usage_usec") or 0) / 1e6
            return used if self.dedicated else used - own
        reaped = times.children_user + times.children_system + (own if self.dedicated else 0)
        return max(sum(self.seen.values()), reaped)

    def _sample(self, now):
        memory, cpu = self._measure()
        then, before = self.last
        cores = (cpu - before) / (now - then) if now > then else 0.0
        self.last = (now, cpu)
        self.peak_cores, self.memory_peak = max(self.peak_cores, cores), max(self.memory_peak, memory)
        self.series.append([round(now - self.started, 1), round(cores, 3), memory, self.gpu_memory])
        if len(self.series) > SERIES_POINTS:
            self.series = downsample(self.series)

    def _sample_gpus(self):
        """GPU memory and utilisation; once nvidia-smi fails, GPUs are no longer sampled."""
        devices = nvidia_smi("gpu", ("index", "uuid", "name", "memory.used", "utilization.gpu"))
        processes = ("gpu_uuid", "pid", "used_memory")
        apps = [] if self.dedicated or devices is None else nvidia_smi("compute-apps", processes)
        if devices is None or apps is None:
            self.devices = []
            return
        mine, own = set(self.members()), {}
        for uuid, pid, used in apps:
            if pid.isdigit() and int(pid) in mine:
                own[uuid] = own.get(uuid, 0) + (_number(used) or 0) * MIB
        self.gpu_memory = 0
        for index, uuid, name, used, busy in devices:
            if self.devices is not None and not {index, uuid} & set(self.devices):
                continue
            memory = int((_number(used) or 0) * MIB if self.dedicated else own.get(uuid, 0))
            gpu = self.gpus.setdefault(index, {"name": name, "memory_peak_bytes": 0, "busy": [0.0, 0]})
            gpu["memory_peak_bytes"] = max(gpu["memory_peak_bytes"], memory)
            if _number(busy) is not None:  # Utilisation samples: their sum and count.
                gpu["busy"] = [gpu["busy"][0] + _number(busy), gpu["busy"][1] + 1]
            self.gpu_memory += memory

    def _save(self, now, final=False):
        marks, seconds, cpu = read_phases(self.root), now - self.started, self.last[1] - self.baseline
        gpus = [
            {
                "index": index,
                "name": gpu["name"],
                "memory_peak_bytes": gpu["memory_peak_bytes"],
                "mean_utilisation": round(gpu["busy"][0] / gpu["busy"][1], 1) if gpu["busy"][1] else None,
            }
            for index, gpu in self.gpus.items()
        ]
        record = {
            "schema_version": 1,
            "final": final,
            "method": "proc" if self.cgroup is None else "cgroup",
            "seconds": round(seconds, 3),
            "phases": phase_seconds(marks, self.started, now),
            "workload_started": workload_started(marks),
            "cpu_seconds": round(cpu, 3),
            "mean_cores": round(cpu / seconds, 3) if seconds > 0 else 0.0,
            "peak_cores": round(self.peak_cores, 3),
            "memory_peak_bytes": self.memory_peak,
            "charged_peak_bytes": self.cgroup and _count(self.cgroup / "memory.peak"),
            "oom_kills": self.cgroup and _keyed(self.cgroup / "memory.events", "oom_kill"),
            "gpus": gpus,
            "limits": self.limits,
            "machine": {**self.machine, "gpus": [gpu["name"] for gpu in gpus]},
            "series": self.series,
        }
        try:
            _write_json(self.root / USAGE_FILE, record)
        except OSError:  # Such as a full disk; the next save tries again.
            pass
        return record


def _measure_container(root):
    """Measure the whole container, which holds only this run, from a daemon thread until exit."""
    cgroup = own_cgroup()
    usage = Usage(
        root,
        _process_ids,
        cgroup=cgroup if cgroup == CGROUP_ROOT else None,
        dedicated=True,
        gpus=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    atexit.register(usage.finish)  # A script's workload ends with this process; a notebook's too.

    def sample():
        while not usage.final:
            usage.tick()
            time.sleep(SELF_TICK_SECONDS)

    threading.Thread(target=sample, daemon=True).start()


def safe_relative(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or not p.parts:
        raise ValueError("Path must stay inside the project: " + name)
    return p.as_posix()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path, size=None):
    """The SHA-256 of a file, or of its first size bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(MIB if size is None else min(MIB, size - stream.tell())):
            digest.update(chunk)
    return digest.hexdigest()


def tree_size(path, seen=None):
    """(bytes, latest change) of a file, or of every file below a folder; links are not followed.

    A file with several hard links takes its space once, so it counts once: seen holds the
    (device, inode) of the files counted so far. Pass one set to several calls whose trees share files.
    """
    seen = set() if seen is None else seen
    stat = os.lstat(path)
    size, latest = 0, stat.st_mtime
    if not os.path.isdir(path):  # Measured as a folder holding only this file.
        tree = [(os.path.dirname(path), [], [os.path.basename(path)])]
    else:
        tree = [] if os.path.islink(path) else os.walk(path)
    for current, _dirs, files in tree:
        for name in files:
            try:
                found = os.lstat(os.path.join(current, name))
            except OSError:  # Gone meanwhile.
                continue
            if (found.st_dev, found.st_ino) not in seen:
                seen.add((found.st_dev, found.st_ino))
                size += found.st_size
            latest = max(latest, found.st_mtime)
    return size, latest


def manifest_records(data, digest):
    """The file records of a bundle manifest, after checking them against the bundle's digest."""
    records = data["files"]
    if json_digest(records) != digest or data.get("digest") != digest or data.get("schema_version") != 1:
        raise ValueError("Bundle manifest hash mismatch")
    for name in records:
        safe_relative(name)
    return records


def verify_files(root, records):
    """Check each recorded file: a regular file inside root, with its recorded size and SHA-256."""
    for name, record in records.items():
        file = root / name
        if (
            file.is_symlink()
            or not file.is_file()
            or not file.resolve().is_relative_to(root.resolve())
            or file.stat().st_size != record["size"]
        ):
            raise ValueError("Bundle file invalid: " + name)
        if file_digest(file) != record["sha256"]:
            raise ValueError("Bundle checksum mismatch: " + name)


def unpack_bundle(archive_path, digest, target):
    """Extract a bundle archive into target, refusing members its manifest does not list."""
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        records = manifest_records(manifest, digest)
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(records) | {MANIFEST}:
            raise ValueError("Unexpected or duplicate archive members")
        for info in archive.infolist():
            safe_relative(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Symlinks are forbidden in bundles")
            if info.filename == MANIFEST:
                continue
            if info.file_size != records[info.filename]["size"]:
                raise ValueError("Archive size differs from manifest")
            output = target / info.filename
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, output.open("wb") as sink:
                shutil.copyfileobj(source, sink, MIB)
    verify_files(target, records)
    return target


def _mounts(ref, input_root):
    """Where Kaggle may have mounted a dataset. It lowercases the path, whatever the reference's casing."""
    owner, slug = ref.lower().split("/")[:2]
    return [input_root / "datasets" / owner / slug, input_root / slug]


def _find_bundle(ref, digest, *, input_root=Path("/kaggle/input")):
    roots = _mounts(ref, input_root)
    candidates = []
    for root in roots:
        if not root.is_dir():
            continue
        for manifest_file in root.rglob(MANIFEST):
            try:
                records = manifest_records(json.loads(manifest_file.read_text()), digest)
            except (KeyError, ValueError):
                continue
            verify_files(manifest_file.parent, records)
            candidates.append(("directory", manifest_file.parent, records))
        if not candidates:
            for archive_file in root.rglob("payload.zip"):
                with zipfile.ZipFile(archive_file) as archive:
                    records = manifest_records(json.loads(archive.read(MANIFEST)), digest)
                candidates.append(("archive", archive_file, records))
    # Resolve duplicate paths if two mount conventions alias the same location.
    candidates = list({str(item[1].resolve()): item for item in candidates}.values())
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one verified bundle for {ref}; found {len(candidates)}")
    return candidates[0]


def _local_bundle(path, digest):
    """A bundle the provider already unpacked and verified on this machine."""
    root = Path(os.path.abspath(path))
    return "directory", root, manifest_records(json.loads((root / MANIFEST).read_text()), digest)


def _find_dataset(ref, *, input_root=Path("/kaggle/input")):
    """Where Kaggle mounted an attached dataset, under either of its mount conventions."""
    for root in _mounts(ref, input_root):
        if root.is_dir():
            return root
    raise FileNotFoundError(f"Dataset {ref} is not attached; this account may not be able to read it")


def bootstrap(config):
    """Restore the project and its inputs, set the workload's environment, and enter the project.

    Marks each phase; the workload starts when this returns (a notebook's: the cells after this
    one). Without a supervisor to measure it (on Kaggle), the run measures itself.
    """
    root = Path(os.path.abspath(config.get("working_root", "/kaggle/working")))
    if not config.get("supervised"):
        _measure_container(root)
    _announce_session(config["job_id"])
    mark_phase(root, "restore")
    project = root / "project"
    project.mkdir(parents=True, exist_ok=False)
    _restore_source(config, project)
    inputs = {alias: _resolve_input(bundle) for alias, bundle in config["inputs"].items()}
    _export_environment(config, inputs, root / "outputs")
    os.chdir(project)
    sys.path.insert(0, str(project))
    # On SSH machines the supervisor installed them, into the read-only environment this runs in.
    if config.get("requirements") and not config.get("requirements_installed"):
        mark_phase(root, "install")
        _install_requirements(project / safe_relative(config["requirements"]))
    sys.argv = [config.get("entrypoint") or config["module"], *config["args"]]
    print("KGR workload", config["job_id"], "inputs", json.dumps(inputs), flush=True)
    mark_phase(root, "workload")
    return project


def _announce_session(job_id):
    """Print Kaggle's session ID, which its public API never returns; the runner reads it to cancel."""
    session = re.search(r"-(\d+)-\w+$", os.environ.get("KAGGLE_CONTAINER_NAME", ""))
    if session:
        print(f"KGR workload {job_id} session {session.group(1)}", flush=True)


def _restore_source(config, project):
    """Recreate the project from its embedded files or its bundle, verified against the snapshot."""
    embedded = config.get("inline") or config.get("inline_gzip")
    if embedded:
        for name, value in embedded.items():
            target = project / safe_relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            content = base64.b64decode(value)
            target.write_bytes(gzip.decompress(content) if config.get("inline_gzip") else content)
        verify_files(project, config["source_files"])
        return
    if config.get("source_local"):
        kind, location, records = _local_bundle(config["source_local"], config["source_digest"])
    else:
        kind, location, records = _find_bundle(config["source_ref"], config["source_digest"])
    if kind == "archive":
        unpack_bundle(location, config["source_digest"], project)
        return
    for name in records:
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(location / name, target)
    verify_files(project, records)


def _resolve_input(bundle):
    """Where one input is on this machine: an attached dataset, a path, or a verified bundle."""
    if "dataset" in bundle:
        return str(_find_dataset(bundle["dataset"]))
    if "path" in bundle:
        return _attached_path(bundle["path"])
    if "local" in bundle:
        return str(_local_bundle(bundle["local"], bundle["digest"])[1])
    kind, location, _ = _find_bundle(bundle["ref"], bundle["digest"])
    if kind == "archive":
        location = unpack_bundle(location, bundle["digest"], Path(tempfile.mkdtemp(prefix="kgr-input-")))
    return str(location)


def _attached_path(path):
    """Data already on this machine, attached where it is; a single file arrives in a folder, as copies do."""
    location = os.path.abspath(path)
    if os.path.isfile(location):
        folder = Path(tempfile.mkdtemp(prefix="kgr-input-"))
        (folder / os.path.basename(location)).symlink_to(location)
        location = str(folder)
    return location


def _export_environment(config, inputs, output):
    os.environ.update(config["env"])
    os.environ["KGR_INPUTS_JSON"] = json.dumps(inputs)
    os.environ["KGR_PARAMS_JSON"] = json.dumps(config.get("params", {}))
    for alias, location in inputs.items():
        os.environ["KGR_INPUT_" + alias.upper()] = location
    output.mkdir(exist_ok=True)
    os.environ["KGR_OUTPUT_DIR"] = str(output)
    os.environ["KGR_JOB_ID"] = config["job_id"]
    os.environ["PYTHONUNBUFFERED"] = "1"


def _install_requirements(requirements, python=sys.executable):
    pip = [python, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run([*pip, "-r", str(requirements)], check=True)


def run_script(config):
    bootstrap(config)
    command = [sys.executable, "-u"]
    command += ["-m", config["module"]] if config.get("module") else [config["entrypoint"]]
    subprocess.run(command + config["args"], check=True)

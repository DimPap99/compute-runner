"""Admission on shared machines (D-8): the worker looks at the machine, not only at its own runs.

The SSH tests run the helper on this machine (see test_ssh) with a fake nvidia-smi first on PATH.
The worker tests use fake accounts whose discovery reports their machine's memory and GPUs.
"""

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import fake_ssh
import pytest
from fake_ssh import settle, ssh_account
from typer.testing import CliRunner

from compute_runner import Account, Client, Config, JobSpec
from compute_runner.cli import app
from compute_runner.estimates import MIN_RUNS
from compute_runner.models import ACTIVE, SshSettings
from compute_runner.providers import ssh_remote
from compute_runner.providers.base import GpuUse
from compute_runner.runtime import MIB
from compute_runner.worker import Capacity, Discovery
from compute_runner.worker.capacity import MEMORY_MARGIN
from compute_runner.worker.placement import Slots

from conftest import Machine, make_config, record_run

# The SSH tests' machine; bound here rather than imported, so tests can take it as an argument.
lab = fake_ssh.lab

HOME, OTHER = "kaggle:tester", "kaggle:other"
GIB = 2**30
# A job's estimated peak memory, and a GPU job's peak GPU memory: any sizes; whole GiB keep reasons exact.
PEAK, GPU_PEAK = 4 * GIB, 2 * GIB
# Available memory in bytes: at MEMORY_MARGIN (1.2, D-8) times PEAK, the least that admits a job, and
# a byte below it.
AT = math.ceil(MEMORY_MARGIN * PEAK)
BELOW = AT - 1
# The workload phase of each earlier run, in seconds: any length.
RUN_SECONDS = 60.0
# Total memory of each fake GPU, in bytes; only free memory matters to admission.
GPU_TOTAL = 16 * GIB
# Two GPUs as the fake nvidia-smi lists them (memory in MiB): GPU 0 has the more free memory, so a
# rule that ignored other processes would hand it out first.
TWO_GPUS = "0, GPU-0, Fake GPU, 16384, 16000\n1, GPU-1, Fake GPU, 16384, 12000\n"
# How long the idle processes of a test live at most; each test stops its own long before.
IDLE_SECONDS = 60

FAKE_NVIDIA_SMI = """
import sys
from pathlib import Path

# Each query is answered with the file of its name beside this script; without it, the query fails
# as a real nvidia-smi fails on a field it does not know: this message and exit status 2.
query = next((arg.split("=")[0] for arg in sys.argv if arg.startswith("--query-")), "--none")
answer = Path(__file__).with_name(query.lstrip("-"))
if not answer.is_file():
    print('Field "unknown" is not a valid field to query.')
    sys.exit(2)
sys.stdout.write(answer.read_text())
"""


class NvidiaSmi:
    """A fake nvidia-smi first on PATH, for the helper and for runs alike (see FAKE_NVIDIA_SMI)."""

    def __init__(self, folder: Path):
        self.folder = folder

    def answer(self, gpus: str, apps: str | None) -> None:
        """gpus answers --query-gpu, apps --query-compute-apps; apps None makes that query fail."""
        (self.folder / "query-gpu").write_text(gpus)
        if apps is None:
            (self.folder / "query-compute-apps").unlink(missing_ok=True)
        else:
            (self.folder / "query-compute-apps").write_text(apps)


@pytest.fixture
def nvidia(tmp_path, monkeypatch):
    folder = tmp_path / "nvidia"
    folder.mkdir()
    script = folder / "nvidia-smi"
    script.write_text(f"#!{sys.executable}\n{FAKE_NVIDIA_SMI}")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return NvidiaSmi(folder)


@pytest.fixture
def idle():
    """Starts idle processes of this user with extra environment variables and returns their IDs;
    they are stopped when the test ends."""
    started = []

    def start(**env):
        environment = {name: value for name, value in os.environ.items() if name != ssh_remote.MARKER}
        command = [sys.executable, "-c", f"import time; time.sleep({IDLE_SECONDS})"]
        started.append(subprocess.Popen(command, env=environment | env))
        return started[-1].pid

    yield start
    for process in started:
        process.kill()
        process.wait()


def gpu(index, *, free=GPU_TOTAL, foreign=0, ours=False) -> dict:
    """One GPU as the SSH helper's JSON lists it (see GpuUse)."""
    return dict(
        index=index, name="Fake GPU", memory_total=GPU_TOTAL, memory_free=free, foreign=foreign, ours=ours
    )


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """kaggle:tester (home) and kaggle:other, whose discovery reads their machines (see Machine), and
    MIN_RUNS earlier runs of train on home that peaked at PEAK. Each client.worker() reads anew."""
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    config = make_config(tmp_path, "tester", "other")
    home, other = Machine(config.state_dir), Machine(config.state_dir, "other")
    client = Client(config=config, providers={HOME: home, OTHER: other})
    for _ in range(MIN_RUNS):
        record_run(client.history, HOME, RUN_SECONDS, memory=PEAK)
    script = tmp_path / "train.py"
    script.write_text("print('training')\n")
    return SimpleNamespace(client=client, home=home, other=other, spec=JobSpec(source=script, name="train"))


# GPUs on the machine ------------------------------------------------------------------------------


def test_d8_a_gpu_busy_with_another_users_process_is_not_handed_out(lab, nvidia):
    # Process 1, the machine's init, uses GPU 0: another user's, whose environment cannot be read
    # (or, for a test run as root, a process without the runner's marker).
    nvidia.answer(TWO_GPUS, "GPU-0, 1\n")
    (lab.project / "gpu.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "Path(os.environ['KGR_OUTPUT_DIR'], 'cuda.txt').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
    )
    ids = [
        lab.client.submit(
            JobSpec(source=lab.project, entrypoint="gpu.py", internet=True, gpu=True, name=f"g{i}")
        ).id
        for i in range(2)
    ]
    lab.client.worker().tick()
    [waiting] = [job for job in map(lab.client.get, ids) if job.state == "queued"]
    assert waiting.wait_reason == "Waiting for a GPU on ssh:lab: 1 of its 2 GPUs runs other processes"
    jobs = settle(lab.client, *ids)
    assert all(job.state == "succeeded" for job in jobs), [job.error for job in jobs]
    # Both ran on GPU 1, one after the other.
    assert [(job.result_dir / "outputs/cuda.txt").read_text() for job in jobs] == ["1", "1"]


def test_d8_gpus_whose_processes_cannot_be_listed_are_handed_out_as_before(lab, nvidia):
    nvidia.answer(TWO_GPUS, None)
    found = Discovery()
    found.record(lab.machine.inventory(), time.time())
    assert found.memory_available > 0 and found.devices == ["Fake GPU", "Fake GPU"]
    assert [(gpu.index, gpu.foreign, gpu.ours) for gpu in found.gpus] == [(0, None, False), (1, None, False)]
    assert Capacity(lab.client.config, {"ssh:lab": found}, []).free("ssh:lab", "gpu") == 2
    assert lab.machine._free_gpu() == "0"  # The one with the most free memory.
    assert lab.machine.diagnose()["warning"] == (
        "nvidia-smi does not list the processes using the GPUs, so admission counts only this runner's "
        "runs on them"
    )


def test_doctor_warns_when_nvidia_smi_does_not_list_a_gpu_runs_may_use(lab, nvidia):
    nvidia.answer(TWO_GPUS, "")
    settings = lab.machine.settings.model_copy(update={"gpus": [0, 3]})
    lab.machine.account = lab.machine.account.model_copy(update={"ssh": settings})
    assert lab.machine.diagnose()["warning"] == "Runs may use GPUs 0, 3, but nvidia-smi does not list 3"


def test_d8_gpu_use_reads_nvidia_smi_as_real_drivers_print_it(nvidia, idle):
    # Rows as real nvidia-smi prints them (captures of nvidia_gpu_exporter, UUIDs masked there): an
    # H100 in MIG mode under CUDA load (driver 590.48.01) lists the processes on its MIG devices with
    # the parent GPU's UUID, and a GB10 (580.173.02) has no memory figures.
    gpu = "GPU-00000000-0000-0000-0000-000000000000"
    ours, theirs = idle(KGR_RUN_MARKER="run-1"), idle()
    live = {"kgr-run-a1": {"resource": "gpu", "gpu": "0", "marker": "run-1"}}
    nvidia.answer(f"0, {gpu}, NVIDIA H100 80GB HBM3, 81559, 69956\n", f"{gpu}, {ours}\n{gpu}, {theirs}\n")
    h100 = dict(index=0, name="NVIDIA H100 80GB HBM3", memory_total=81559 * MIB, memory_free=69956 * MIB)
    assert ssh_remote.gpu_use(live) == [{**h100, "foreign": 1}]
    # No compute process prints nothing under noheader, with exit status 0: none, not unknown.
    nvidia.answer(f"0, {gpu}, NVIDIA GB10, [N/A], [N/A]\n", "")
    gb10 = dict(index=0, name="NVIDIA GB10", memory_total=None, memory_free=None, foreign=0)
    assert ssh_remote.gpu_use(live) == [gb10]


def test_the_helper_reads_memory_and_gpus_and_survives_unexpected_output(nvidia, idle, tmp_path, monkeypatch):
    ours, own_work = idle(KGR_RUN_MARKER="run-1"), idle()
    nvidia.answer(
        "0, GPU-a, NVIDIA A100-SXM4-40GB, 40960, 1024\n1, GPU-b, A name, with a comma, 16384, [N/A]\n"
        "not a GPU\nx, GPU-c, An index that is no number, 1, 1\n,,,,\n\n",
        # Another user's process, the user's own work, a live run's process, a process without a
        # readable ID, a GPU nvidia-smi did not list, and a line that is no row.
        f"GPU-a, 1\nGPU-a, {own_work}\nGPU-b, {ours}\nGPU-b, [N/A]\nGPU-z, 7\nNo running processes found\n",
    )
    live = {"kgr-run-a1": {"resource": "gpu", "gpu": "1", "marker": "run-1"}}
    a100 = dict(index=0, name="NVIDIA A100-SXM4-40GB", memory_total=40960 * MIB, memory_free=1024 * MIB)
    odd = dict(index=1, name="A name, with a comma", memory_total=16384 * MIB, memory_free=None)
    assert ssh_remote.gpu_use(live) == [{**a100, "foreign": 2}, {**odd, "foreign": 1}]
    # Processes that cannot be listed are unknown, not absent.
    nvidia.answer(TWO_GPUS, None)
    assert [gpu["foreign"] for gpu in ssh_remote.gpu_use(live)] == [None, None]
    nvidia.answer("garbage\n\x7f\x01 more garbage, ,\n", "garbage")
    assert ssh_remote.gpu_use(live) == []
    monkeypatch.setenv("PATH", str(tmp_path))  # No nvidia-smi at all.
    assert ssh_remote.gpu_use(live) == []
    assert ssh_remote._memory_available() > 0
    monkeypatch.setattr("compute_runner.runtime._read", lambda path: "MemTotal: 1 kB\nMemAvailable: lots\n")
    assert ssh_remote._memory_available() is None


def test_d8_gpus_that_other_processes_use_are_taken_slots(tmp_path):
    # wide may use three GPUs with two slots, so one GPU others use leaves both slots free.
    settings = SshSettings(host="h", username="u", gpus=[0, 1, 2])
    wide = Account(provider="ssh", user="wide", gpu_limit=2, ssh=settings)
    config = Config(accounts=[ssh_account(gpu_limit=2), wide], state_dir=tmp_path / "state")
    now = time.time()

    def capacity(account, *gpus):
        found = Discovery(checked_at=now, gpus=[GpuUse.from_json(item) for item in gpus])
        return Capacity(config, {account: found}, [])

    busy = capacity("ssh:lab", gpu(0, foreign=1), gpu(1))
    assert busy.free("ssh:lab", "gpu") == 1 and busy.obstacle("ssh:lab", "gpu") is None
    # Placement sees the slot as busy until a time nothing estimates.
    assert Slots.build(busy, None, [], now).ready[("ssh:lab", "gpu")] == [now, math.inf]
    full = capacity("ssh:lab", gpu(0, foreign=1), gpu(1, foreign=2))
    reason = "Waiting for a GPU on ssh:lab: 2 of its 2 GPUs run other processes"
    assert full.obstacle("ssh:lab", "gpu") == reason
    # Unknown processes take nothing, as before D-8; a GPU of this runner's runs is counted by its run.
    assert capacity("ssh:lab", gpu(0, foreign=None), gpu(1, foreign=3, ours=True)).free("ssh:lab", "gpu") == 2
    assert capacity("ssh:wide", gpu(0, foreign=1), gpu(1), gpu(2)).free("ssh:wide", "gpu") == 2
    assert capacity("ssh:wide", gpu(0, foreign=1), gpu(1, foreign=1), gpu(2)).free("ssh:wide", "gpu") == 1


# Memory -------------------------------------------------------------------------------------------


def test_d8_a_job_waits_while_free_memory_is_below_the_margin_times_its_peak(shared):
    shared.home.memory_available = BELOW
    job = shared.client.submit(shared.spec)
    shared.client.worker().tick()
    waiting = shared.client.get(job.id)
    assert waiting.state == "queued" and not shared.home.pushes
    assert waiting.wait_reason == (
        f"Waiting for memory on {HOME}: 4.8 GiB available, below 1.2 times the job's estimated peak "
        "of 4.0 GiB"
    )
    shared.home.memory_available = AT
    shared.client.worker().tick()
    assert shared.client.get(job.id).state == "remote_queued" and len(shared.home.pushes) == 1


def test_d8_runs_started_since_the_reading_reserve_their_peaks_and_hold_later_jobs(shared):
    shared.home.memory_available = 2 * PEAK  # Room for one run within the margin, not for two.
    first, second = (shared.client.submit(shared.spec).id for _ in range(2))
    small = shared.client.submit(shared.spec.model_copy(update={"name": "small"})).id  # No estimate.
    shared.client.worker().tick()
    assert shared.client.get(first).state == "remote_queued"
    # The first run started after the reading, so its peak comes off the memory the reading found.
    reason = shared.client.get(second).wait_reason
    assert reason.startswith(f"Waiting for memory on {HOME}: 4.0 GiB available")
    # Alone it would start, but it keeps its place in the queue behind the larger job.
    held = shared.client.get(small)
    assert held.state == "queued" and held.wait_reason == f"Queued behind a job waiting for memory on {HOME}"
    assert len(shared.home.pushes) == 1


def test_d8_failover_moves_a_job_only_to_an_account_whose_memory_admits_it(shared):
    shared.client.config.failover = "auto"
    shared.home.memory_available = shared.other.memory_available = BELOW
    job = shared.client.submit(shared.spec)
    shared.client.worker().tick()
    held = shared.client.get(job.id)
    assert held.account == HOME and held.state == "queued" and held.suggested_account is None
    assert not shared.home.pushes and not shared.other.pushes
    shared.other.memory_available = AT
    shared.client.worker().tick()
    moved = shared.client.get(job.id)
    assert moved.account == OTHER and moved.state == "remote_queued" and len(shared.other.pushes) == 1


def test_d8_a_dispatch_cycle_reads_the_active_jobs_once_however_many_jobs_it_admits(shared, monkeypatch):
    # Home's memory holds every job; other's admits each, so each held job asks admission there too.
    shared.client.config.failover = "ask"
    shared.home.memory_available, shared.other.memory_available = BELOW, AT
    jobs = [shared.client.submit(shared.spec).id for _ in range(3)]
    store, reads = shared.client.store, []
    listed = store.list

    def counted(states=None, **selection):
        if states == ACTIVE:
            reads.append(states)
        return listed(states, **selection)

    monkeypatch.setattr(store, "list", counted)
    shared.client.worker().dispatcher.dispatch(listed({"queued"}))
    assert [shared.client.get(job).suggested_account for job in jobs] == [OTHER] * 3
    assert len(reads) == 1


def test_d8_placement_keeps_a_job_off_a_machine_short_of_free_memory(shared):
    # Both accounts estimate the job alike, so without the memory check it would stay on home.
    shared.client.config.placement = "estimate"
    shared.home.memory_available = BELOW
    job = shared.client.submit(shared.spec)
    shared.client.worker().tick()
    placed = shared.client.get(job.id)
    assert placed.account == OTHER and placed.state == "remote_queued" and not shared.home.pushes


def test_d8_a_gpu_job_waits_for_a_free_gpu_with_its_peak_free(shared):
    for _ in range(MIN_RUNS):
        record_run(shared.client.history, HOME, RUN_SECONDS, memory=PEAK, gpu_memory=GPU_PEAK, gpu=True)
    shared.client.config.accounts[0].gpu_limit = 2
    shared.home.gpus = [gpu(0, free=2 * GPU_PEAK), gpu(1, free=GPU_PEAK // 2)]  # Room on GPU 0 only.
    spec = shared.spec.model_copy(update={"gpu": True})
    first, second = (shared.client.submit(spec).id for _ in range(2))
    shared.client.worker().tick()
    assert shared.client.get(first).state == "remote_queued"
    # The first run took GPU 0, the free one with the most free memory, after the reading.
    assert shared.client.get(second).wait_reason == (
        f"Waiting for GPU memory on {HOME}: no free GPU has the job's estimated peak of 2.0 GiB"
    )


# Settings ---------------------------------------------------------------------------------------


def test_account_add_names_the_gpus_an_ssh_machine_may_use(tmp_path, monkeypatch):
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("KGR_STATE_DIR", str(tmp_path / "state"))
    runner = CliRunner()

    def add(*options):
        return runner.invoke(app, ["--json", "account", "add", "ssh", "lab", *options])

    def saved():
        [account] = Client().config.accounts
        return account.ssh.gpus, account.gpu_limit, account.gpu_devices

    assert add("--host", "10.0.0.5", "--login", "me", "--gpus", "0,2").exit_code == 0
    assert saved() == ([0, 2], 2, [0, 2])  # A slot for each GPU named.
    assert add("--gpu-limit", "1").exit_code == 0
    assert saved() == ([0, 2], 1, [0, 2])
    refused = [
        (("--gpu-limit", "3"), "gpus names only 2 GPUs"),
        (("--gpus", "0,x"), "--gpus takes GPU indexes"),
        (("--gpus", "1,1"), "distinct GPU indexes"),
    ]
    for options, message in refused:
        result = add(*options)
        assert result.exit_code != 0 and message in str(result.exception), options
    assert add("--gpus", "none").exit_code == 0
    assert saved() == (None, 1, [0])  # The first gpu_limit GPUs again.

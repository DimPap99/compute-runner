"""A run's own measurement (runtime.Usage and its helpers), without a supervisor or an SSH machine."""

import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from compute_runner import runtime
from compute_runner.providers import ssh_remote
from compute_runner.runtime import (
    MIB,
    NO_LIMITS,
    PHASES_FILE,
    USAGE_FILE,
    Usage,
    downsample,
    failure_cause,
    mark_phase,
    phase_seconds,
    read_phases,
)


def test_d3_phases_add_up_to_the_run_time():
    marks = [("install", 12.0), ("restore", 20.0), ("install", 21.0), ("workload", 25.0)]
    found = phase_seconds(marks, 10.0, 40.0)
    assert found == {"start": 2.0, "install": 12.0, "restore": 1.0, "workload": 15.0}
    assert sum(found.values()) == 30.0
    assert phase_seconds([], 10.0, 12.5) == {"start": 2.5}


def test_d3_phase_marks_are_appended_and_a_line_counts_once_it_is_whole(tmp_path):
    mark_phase(tmp_path, "restore")
    mark_phase(tmp_path, "workload")
    with open(tmp_path / PHASES_FILE, "a") as stream:
        stream.write("install 12")  # A writer caught mid-line.
    marks = read_phases(tmp_path)
    assert [name for name, _ in marks] == ["restore", "workload"] and marks[0][1] <= marks[1][1]
    assert read_phases(tmp_path / "elsewhere") == []


def test_d3_a_long_series_is_halved_keeping_peaks_and_cpu_time():
    # [seconds, mean cores since the point before, memory, GPU memory]
    series = [[1.0, 4.0, 10, 0], [4.0, 1.0, 50, 7], [5.0, 2.0, 20, 0]]
    # 4 core-seconds in the first second and 3 in the next three: 7 over 4 seconds.
    assert downsample(series) == [[4.0, 1.75, 50, 7], [5.0, 2.0, 20, 0]]


def test_d10_failure_causes_follow_one_rule():
    assert (
        failure_cause({"oom_kills": 1, "workload_started": True}, timed_out=True, cancelled=True)
        == "cancelled"
    )
    assert failure_cause({"oom_kills": 1, "workload_started": True}, timed_out=True) == "timeout"
    assert failure_cause({"oom_kills": 1, "workload_started": False}) == "out_of_memory"
    assert failure_cause({"oom_kills": 0, "workload_started": True}) == "workload"
    assert failure_cause({"oom_kills": None, "workload_started": False}) == "setup"


def test_d3_a_cgroup_gives_exact_cpu_time_oom_kills_and_charged_memory(tmp_path):
    group = tmp_path / "group"
    group.mkdir()
    for name, text in {
        "cpu.stat": "usage_usec 2500000\nuser_usec 2000000\n",
        "memory.events": "low 0\noom 1\noom_kill 1\n",
        "memory.peak": "4000000000\n",
        "memory.max": "209715200\n",
        "cpu.max": "150000 100000\n",
    }.items():
        (group / name).write_text(text)
    usage = Usage(tmp_path / "work", lambda: [], cgroup=group, dedicated=True)
    (group / "cpu.stat").write_text("usage_usec 4500000\n")  # Two seconds since the run started.
    record = usage.finish()
    assert record["method"] == "cgroup" and record["cpu_seconds"] == 2.0
    assert record["oom_kills"] == 1 and record["charged_peak_bytes"] == 4000000000
    # What the run could use is the machine within its cgroup's limits.
    machine = record["machine"]
    assert machine["memory_bytes"] == 209715200 and machine["cores"] == min(1.5, len(os.sched_getaffinity(0)))
    assert json.loads((tmp_path / "work" / USAGE_FILE).read_text()) == record
    assert record["final"] and usage.finish() is record


def test_d3_without_a_cgroup_processes_are_sampled_and_oom_kills_are_unknown(tmp_path):
    for cgroup in (None, tmp_path / "unreadable"):
        record = Usage(tmp_path / "work", lambda: [os.getpid()], cgroup=cgroup).finish()
        assert (
            record["method"] == "proc"
            and record["oom_kills"] is None
            and record["charged_peak_bytes"] is None
        )
        assert record["memory_peak_bytes"] > 0 and record["limits"] == NO_LIMITS and record["gpus"] == []


def test_d3_gpu_memory_is_the_runs_own_on_a_shared_machine_and_the_devices_on_kaggle(tmp_path, monkeypatch):
    answers = {
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu": (
            "0, GPU-a, NVIDIA A100, 30000, 80\n1, GPU-b, NVIDIA A100, 500, [N/A]\n"
        ),
        "--query-compute-apps=gpu_uuid,pid,used_memory": (
            f"GPU-a, {os.getpid()}, 1000\nGPU-a, 1, 20000\nGPU-b, {os.getpid()}, 300\n"
        ),
    }
    monkeypatch.setattr(runtime, "command_output", lambda command, timeout=30: answers[command[-1]])
    shared = Usage(tmp_path / "ssh", lambda: [os.getpid()], gpus="0")
    shared.tick()
    record = shared.finish()
    expected = {
        "index": "0",
        "name": "NVIDIA A100",
        "memory_peak_bytes": 1000 * MIB,
        "mean_utilisation": 80.0,
    }
    assert record["gpus"] == [expected] and record["machine"]["gpus"] == ["NVIDIA A100"]
    kaggle = Usage(tmp_path / "kaggle", lambda: [], dedicated=True)
    kaggle.tick()
    record = kaggle.finish()
    assert [gpu["memory_peak_bytes"] for gpu in record["gpus"]] == [30000 * MIB, 500 * MIB]
    assert record["gpus"][1]["mean_utilisation"] is None


def test_d3_a_run_on_a_gpu_in_mig_mode_is_measured_through_the_parent_gpu(tmp_path, monkeypatch):
    # Rows as a real H100 in MIG mode prints them (driver 590.48.01, capture of nvidia_gpu_exporter):
    # no utilisation, and processes on its MIG devices listed with the parent GPU's UUID.
    gpu, name = "GPU-00000000-0000-0000-0000-000000000000", "NVIDIA H100 80GB HBM3"
    answers = {
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu": f"0, {gpu}, {name}, 11125, [N/A]\n",
        "--query-compute-apps=gpu_uuid,pid,used_memory": f"{gpu}, {os.getpid()}, 2296\n{gpu}, 1, 7484\n",
    }
    monkeypatch.setattr(runtime, "command_output", lambda command, timeout=30: answers[command[-1]])
    usage = Usage(tmp_path, lambda: [os.getpid()], gpus="0")
    usage.tick()
    expected = {"index": "0", "name": name, "memory_peak_bytes": 2296 * MIB, "mean_utilisation": None}
    assert usage.finish()["gpus"] == [expected]


def test_d3_a_gpu_name_with_commas_is_read_alike_by_measurement_and_inventory(tmp_path, monkeypatch):
    # One reader serves D-3's measurement and D-8's inventory (ssh_remote.gpu_use), so both keep
    # a name that holds commas whole and read the fields after it.
    name = "NVIDIA A100, SXM4, 40GB"
    answers = {
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu": f"0, GPU-a, {name}, 3000, 50\n",
        "--query-gpu=index,uuid,name,memory.total,memory.free": f"0, GPU-a, {name}, 40960, 1024\n",
        "--query-compute-apps=gpu_uuid,pid": "",
    }
    monkeypatch.setattr(runtime, "command_output", lambda command, timeout=30: answers[command[-1]])
    measured = Usage(tmp_path, lambda: [], dedicated=True)
    measured.tick()
    record = measured.finish()
    assert record["gpus"] == [
        {"index": "0", "name": name, "memory_peak_bytes": 3000 * MIB, "mean_utilisation": 50.0}
    ]
    expected = dict(index=0, name=name, memory_total=40960 * MIB, memory_free=1024 * MIB, foreign=0)
    assert ssh_remote.gpu_use({}) == [expected]


def test_d3_gpus_are_no_longer_sampled_once_nvidia_smi_fails(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runtime, "command_output", lambda command, timeout=30: calls.append(command))
    usage = Usage(tmp_path, lambda: [], intervals={"gpu": 0})
    usage.tick()
    usage.tick()
    assert len(calls) == 1 and usage.finish()["gpus"] == []
    assert Usage(tmp_path, lambda: [], gpus="").tick() is None and len(calls) == 1  # A CPU job sees no GPU.


def test_d3_a_run_without_a_supervisor_measures_itself_until_it_exits(tmp_path):
    # As on Kaggle: the runtime alone, with its source embedded.
    code = b"print('ran')\n"
    config = dict(
        job_id="j",
        working_root=str(tmp_path / "work"),
        inline={"t.py": base64.b64encode(code).decode()},
        source_files={"t.py": {"size": len(code), "sha256": hashlib.sha256(code).hexdigest()}},
        inputs={},
        env={},
        args=[],
        module=None,
        entrypoint="t.py",
        requirements=None,
    )
    script = Path(runtime.__file__).read_text() + f"\nrun_script({config!r})\n"
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True)
    usage = json.loads((tmp_path / "work" / USAGE_FILE).read_text())
    assert (
        usage["final"]
        and usage["workload_started"]
        and set(usage["phases"]) == {"start", "restore", "workload"}
    )
    assert usage["limits"] == NO_LIMITS

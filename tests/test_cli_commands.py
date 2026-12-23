"""The human and agent commands for looking across jobs and accounts, and for acting on several jobs."""

import json
import time

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from compute_runner.cli import app
from compute_runner.cli import views as views_module
from compute_runner.cli.options import WORKLOAD
from compute_runner.mcp_server import OPTION_NAMES, Workload
from compute_runner.worker import DISCOVERY

from conftest import due, finished_long_ago


def test_both_submit_commands_take_the_same_workload_options():
    command = get_command(app)

    def options(*path):
        found = command
        for name in path:
            found = found.commands[name]
        return {param.name for param in found.params}

    shared = {
        "entrypoint",
        "module",
        "gpu",
        "internet",
        "accelerator",
        "timeout",
        "arg",
        "param",
        "name",
        "input",
        "memory_limit",
        "core_limit",
    }
    assert shared | {"requirements"} <= options("submit") & options("agent", "submit")


def test_d12_the_mcp_workload_takes_the_options_of_the_submit_commands():
    # Both lists are kept by hand; the MCP tool's path is the commands' source argument.
    assert set(OPTION_NAMES) <= set(Workload.model_fields)
    assert {OPTION_NAMES.get(name, name) for name in Workload.model_fields} - {"path"} == set(WORKLOAD)


def test_d12_the_mcp_workload_passes_params_and_inputs_as_mappings(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print(1)\n")
    inputs = {"data": str(tmp_path), "base": "kaggle:owner/slug"}
    params = {"lr": "0.1", "epochs": 3}  # Typed already, so "0.1" stays text.
    [spec] = Workload(path=str(script), params=params, inputs=inputs, timeout_seconds=60).specs()
    assert spec.params == params and spec.timeout_seconds == 60
    assert {alias: str(value) for alias, value in spec.inputs.items()} == inputs
    with pytest.raises(ValueError, match="--input takes ALIAS=PATH"):
        Workload(path=str(script), inputs={"data": ""}).specs()


def test_list_filters_and_shows_names_as_written(setup, cli):
    client, backend, spec = setup
    cli.use(client)
    client.submit(spec.model_copy(update={"name": "a[/b] [bold]x"}))
    client.submit(spec.model_copy(update={"name": "trainer", "gpu": True}))
    done = client.submit(spec.model_copy(update={"name": "done"}))
    client.cancel(done.id)
    assert "a[/b] [bold]x" in cli("list", text=True)
    listed = cli("--json", "list", "gpu")
    assert [job["spec"]["name"] for job in listed] == ["trainer"]
    assert "done" not in cli("list", "--active", text=True)
    assert "done" in cli("list", "--state", "cancelled", text=True)
    newest = cli("--json", "list", "--limit", "2")
    assert [job["spec"]["name"] for job in newest] == ["trainer", "done"]
    assert "States must be a nonempty list of" in str(
        CliRunner().invoke(app, ["list", "--state", "nope"]).exception
    )


def test_account_list_and_gpus_show_totals_quota_reset_and_devices(setup, cli):
    client, backend, spec = setup
    cli.use(client)
    client.submit(spec.model_copy(update={"gpu": True}))
    client.worker().tick()
    saved = client.config.state_dir / DISCOVERY
    found = json.loads(saved.read_text())
    found["kaggle:tester"] |= {"gpu_refresh_at": time.time() + 2 * 86400 + 60, "devices": ["Tesla T4"]}
    saved.write_text(json.dumps(found))
    accounts = cli("account", "list", text=True)
    assert "Total" in accounts and "1/1" in accounts and "27.8h" in accounts and "Failover: ask" in accounts
    gpus = cli("gpus", text=True)
    assert "in 2d 0h" in gpus and "Tesla T4" in gpus


def test_running_watch_redraws_until_interrupted(setup, cli, monkeypatch):
    client, backend, spec = setup
    cli.use(client)
    client.submit(spec.model_copy(update={"name": "watched"}))
    client.worker().tick()
    redraws = []

    def sleep(seconds):
        redraws.append(seconds)
        if len(redraws) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(views_module.time, "sleep", sleep)
    output = cli("running", "--watch", "--interval", "5", text=True)
    assert "watched" in output and redraws == [5, 5]


def test_logs_tail_prints_only_the_last_lines(setup, cli):
    client, backend, spec = setup
    cli.use(client)
    job = client.submit(spec)
    client.worker().tick()
    backend.remote[client.get(job.id).remote_ref]["state"] = "COMPLETE"
    backend.logs = lambda ref, follow=False: iter(["one\ntwo\nthree\n"])
    due(client, job.id)
    client.worker().tick()
    assert cli("logs", job.id[:8], "--tail", "2", text=True) == "two\nthree\n"


def test_several_jobs_are_cancelled_after_confirmation_and_failed_ones_rerun(setup, cli):
    client, backend, spec = setup
    cli.use(client)
    batch = client.submit_batch([spec] * 3, request_key="three")
    ids = [job.id for job in batch.jobs]
    assert "Aborted" in cli("cancel", "--batch", batch.id, input="n\n", code=1, text=True)
    assert all(client.get(job_id).state == "queued" for job_id in ids)
    assert "Cancelled 3 of 3 jobs" in cli("cancel", "--batch", batch.id, "--yes", text=True)
    rerun = cli("--json", "retry", "--batch", batch.id, "--state", "cancelled")
    assert sorted(job["parent_id"] for job in rerun) == sorted(ids)


def test_cleanup_reports_and_deletes_after_confirmation(setup, cli):
    client, backend, spec = setup
    cli.use(client)
    backend.artifacts = lambda: []
    job = client.submit(spec)
    client.worker().tick()
    finished_long_ago(client, job.id)
    report = cli("cleanup", text=True)
    assert f"jobs/{job.id}" in report and "--delete removes them" in report
    cli("cleanup", "--delete", input="n\n", code=1, text=True)
    assert (client.config.state_dir / "jobs" / job.id).exists()
    # Its staging folder, then its record.
    assert "Deleted 2 items" in cli("cleanup", "--delete", "--yes", text=True)
    assert not (client.config.state_dir / "jobs" / job.id).exists() and client.list() == []


def test_agent_commands_for_the_whole_picture(setup, cli):
    client, backend, spec = setup
    cli.use(client)
    batch = client.submit_batch([spec, spec.model_copy(update={"gpu": True})], request_key="two")
    client.worker().tick()

    assert cli("agent", "overview")["running"]["counts"] == {"cpu": 1, "gpu": 1, "unknown": 0}
    assert cli("agent", "status", "--resource", "gpu")["total"] == 1
    assert cli("agent", "running", "--resource", "cpu")["total"] == 1
    assert cli("agent", "cleanup")["totals"]["reclaimable"]["count"] == 0
    assert cli("agent", "cancel", "--batch", batch.id)["cancelled"] == 2
    assert "Select either job IDs or a batch" in cli("agent", "cancel", code=1)["error"]

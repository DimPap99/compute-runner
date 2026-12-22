"""D-12: the agent operations as MCP tools, through the SDK's in-memory client (the mcp extra)."""

import asyncio
import json

import pytest
from typer.testing import CliRunner

from compute_runner import mcp_server
from compute_runner.cli import app
from compute_runner.store import config_path

from conftest import make_config

mcp = pytest.importorskip("mcp")

READ = ["overview", "status", "changes", "logs", "outputs", "accounts", "running", "machines", "estimate"]
ACTIONS = ["submit", "retry", "continue_run", "move", "cancel"]
# (readOnlyHint, destructiveHint, idempotentHint, openWorldHint) as each tool is listed; None: unset.
HINTS = {
    **{name: (True, None, None, False) for name in ["overview", "status", "changes", "outputs", "estimate"]},
    **{name: (True, None, None, True) for name in ["logs", "accounts", "running", "machines"]},
    "wait": (True, None, None, False),
    "cleanup_report": (True, None, None, True),
    **{name: (False, False, True, True) for name in ["submit", "retry", "continue_run", "move"]},
    "cancel": (False, True, True, True),
}
ASK = {"anthropic/requiresUserInteraction": True}


def session(server, *calls):
    """Connect an in-memory client to server and return what each call(client) gave."""

    async def run():
        async with mcp.Client(server) as client:
            return [await call(client) for call in calls]

    return asyncio.run(run())


def listed(server):
    async def tools(client):
        return (await client.list_tools()).tools

    return {tool.name: tool for tool in session(server, tools)[0]}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """A queue with a configured account and one submitted job, in folders of the test's own."""
    monkeypatch.setenv("KGR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("KGR_STATE_DIR", str(tmp_path / "state"))
    config = make_config(tmp_path, "tester")
    config_path().parent.mkdir(parents=True)
    config_path().write_text(config.model_dump_json())
    script = tmp_path / "train.py"
    script.write_text("print('trained')\n")
    return config, script


def test_d12_mcp_lists_the_agent_tools_with_their_annotations(queue):
    tools = listed(mcp_server.server())
    assert list(tools) == [*READ, "wait", "cleanup_report", *ACTIONS]
    for name, tool in tools.items():
        hints = tool.annotations
        found = (hints.read_only_hint, hints.destructive_hint, hints.idempotent_hint, hints.open_world_hint)
        assert found == HINTS[name], name
        # Only move and cancel make the client ask the user every time.
        assert (tool.meta == ASK) is (name in {"move", "cancel"}), name
        # The agent the server fills in is no argument, and every argument says what it is.
        properties = tool.input_schema["properties"]
        assert "agent" not in properties and all(p.get("description") for p in properties.values()), name
    submit = tools["submit"].input_schema
    assert set(submit["required"]) == {"workload", "request_key"}
    workload = submit["$defs"]["Workload"]
    assert workload["required"] == ["path"]
    assert {"params", "inputs", "gpu", "internet"} <= set(workload["properties"])
    states = tools["status"].input_schema["properties"]["states"]["anyOf"][0]["items"]
    assert "failed" in states["enum"]


def test_d12_mcp_exposes_no_account_or_credential_operation(queue):
    tools = listed(mcp_server.server())
    forbidden = "account_ credential secret export import service init resolve delete".split()
    assert not [name for name in tools for word in forbidden if word in name]
    arguments = {argument for tool in tools.values() for argument in tool.input_schema["properties"]}
    assert not arguments & {"delete", "password", "token", "credentials", "key_file"}
    cleanup = set(tools["cleanup_report"].input_schema["properties"])
    assert cleanup == {"older_than_days", "account", "local", "remote", "limit"}


def call(name, arguments):
    async def calling(client):
        return await client.call_tool(name, arguments)

    return calling


def answer(result):
    [content] = result.content
    return content.text if result.is_error else json.loads(content.text)


def test_d12_a_tool_call_reaches_the_queue_and_each_call_reads_the_settings_again(queue, tmp_path):
    _, script = queue
    workload = {"path": str(script), "params": {"lr": 0.01, "tag": "010"}}

    async def account_added_meanwhile(client):
        config_path().write_text(make_config(tmp_path, "tester", "other").model_dump_json())
        return await client.call_tool("accounts", {})

    submitted, listed_after, replayed, accounts = session(
        mcp_server.server(),
        call("submit", {"workload": workload, "request_key": "first"}),
        call("status", {}),
        call("submit", {"workload": workload, "request_key": "first"}),
        account_added_meanwhile,
    )
    assert not submitted.is_error, answer(submitted)
    [job] = answer(submitted)["jobs"]
    assert job["state"] == "queued" and job["account"] == "kaggle:tester"
    status = answer(listed_after)
    assert status["total"] == 1 and status["jobs"][0]["id"] == job["id"]
    assert answer(replayed)["replayed"] is True and answer(replayed)["jobs"][0]["id"] == job["id"]
    assert [row["id"] for row in answer(accounts)["accounts"]] == ["kaggle:tester", "kaggle:other"]
    # Parameters keep their JSON types: "010" stays text, which --param 010 would read as a number.
    assert mcp_server.Workload(**workload).specs()[0].params == {"lr": 0.01, "tag": "010"}


def test_d12_an_agent_error_comes_back_as_a_tool_error_in_its_own_words(queue):
    missing, bad_limit = session(
        mcp_server.server(), call("outputs", {"job_id": "nosuchjob"}), call("status", {"limit": 0})
    )
    assert missing.is_error and bad_limit.is_error
    assert answer(bad_limit) == "limit must be an integer between 1 and 100"
    assert "nosuchjob" in answer(missing) and "Traceback" not in answer(missing)


def test_d12_mcp_command_serves_only_with_the_extra(queue, monkeypatch):
    monkeypatch.setattr(mcp_server, "MCPServer", None)
    with pytest.raises(ValueError, match=r"pip install 'compute-runner\[mcp\]'"):
        mcp_server.server()
    served = []
    monkeypatch.setattr(mcp_server, "serve", served.append)
    result = CliRunner().invoke(app, ["mcp"])
    assert result.exit_code == 0 and served == [None]


def test_d12_machines_and_a_batch_s_logs_are_tools_too(queue):
    _, script = queue
    workload = {"path": str(script)}

    async def batch_logs(client):
        submitted = answer(await client.call_tool("submit", {"workload": workload, "request_key": "logs"}))
        return await client.call_tool("logs", {"batch_id": submitted["batch_id"]})

    machines, logs = session(mcp_server.server(), call("machines", {}), batch_logs)
    assert not machines.is_error and answer(machines)["machines"] == []  # Kaggle accounts are left out.
    assert not logs.is_error, answer(logs)
    assert len(answer(logs)["jobs"]) == 1

"""The agent operations as MCP tools (D-12), served on stdio by `compute-runner mcp`.

Each tool is a thin call into AgentClient, made fresh for every call, so settings changed during a
session (accounts, placement) apply, as they do for each CLI call. The errors the agent methods
report (providers.ERRORS) come back as tool errors whose text is the message, in the terms of the
tool's definition (Berryman PDF p. 392); anything else is a bug and propagates. Account,
credential, service, resolve and deleting cleanup operations are not tools at all.

Annotations follow ToolAnnotations of the MCP specification (schema 2026-07-28): readOnlyHint
(default false), destructiveHint (default true) and idempotentHint (default false), the latter two
meaningful only when readOnlyHint is false, and openWorldHint (default true). They are hints, and
clients should never make tool use decisions on hints from untrusted servers. So move and cancel,
which SKILL.md makes conditional on the user's approval, also carry Claude Code's
_meta["anthropic/requiresUserInteraction"]: Claude Code then asks the user before every call, in
every permission mode, and no allow rule skips it (code.claude.com/docs/en/mcp, "Require approval
for a specific tool"). An instruction in a tool's description would not be enough, since the
application layer must get the sign-off (Berryman PDF pp. 392-393). submit, retry and continue_run
follow the client's normal permission rules, so the user can allow them.
"""

from __future__ import annotations

import functools
import inspect
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .agent import AgentClient, error_message
from .client import Client
from .models import JobSpec, JobState
from .providers import ERRORS
from .workloads import workload_specs

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import CallToolResult, TextContent, ToolAnnotations
except ImportError:  # The mcp extra is optional; the CLI works without it.
    MCPServer = None

INSTRUCTIONS = (
    "Compute Runner is a local queue that runs workloads on the user's Kaggle accounts and SSH machines; "
    "its worker does the remote work. Start with overview. Tools read local state unless their "
    "description says they ask a provider. submit, retry and continue_run need a request_key: send the "
    "same key again only to replay an interrupted call."
)

JobId = Annotated[str, Field(description="A job ID, or a unique prefix of one")]
JobIds = Annotated[list[str] | None, Field(description="Job IDs or unique prefixes, 1 to 100")]
BatchId = Annotated[str | None, Field(description="A batch ID, as submit and retry return it")]
States = Annotated[list[JobState] | None, Field(description="Only jobs in these states")]
AccountId = Annotated[
    str | None, Field(description="An account ID from accounts, such as kaggle:alice or ssh:lab")
]
Resource = Annotated[Literal["cpu", "gpu"] | None, Field(description="Only what holds CPU or GPU slots")]
Limit = Annotated[int, Field(description="Most jobs listed, 1 to 100; counts cover the whole selection")]
Offset = Annotated[int, Field(description="Jobs to skip: the next_offset of the previous page")]
Live = Annotated[
    bool,
    Field(description="Ask the providers now instead of reading the worker's last check: slower, remote"),
]
RequestKey = Annotated[
    str,
    Field(
        min_length=1,
        description="A key of your own for this request; send the same key again only to replay it after "
        "an interrupted call, which then returns the first call's jobs",
    ),
]

# The Workload fields whose option of the submit commands (cli/options.WORKLOAD) has another name.
OPTION_NAMES = {"timeout_seconds": "timeout", "args": "arg", "params": "param", "inputs": "input"}


class Workload(BaseModel):
    """What to run: a script, a notebook, a project folder or a workload YAML, with overrides that
    apply to each of its jobs (the options of `compute-runner agent submit`)."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Absolute path of a .py script, an .ipynb notebook, a project folder (then give "
        "entrypoint or module), or a workload YAML with one job or a jobs list"
    )
    entrypoint: str | None = Field(None, description="The script or notebook to run, inside a folder")
    module: str | None = Field(None, description="A module of a folder to run as python -m")
    name: str | None = Field(None, description="Experiment name; its runs share a results folder")
    gpu: bool | None = Field(None, description="true for a GPU job, false for CPU; default CPU")
    accelerator: str | None = Field(None, description="A Kaggle accelerator ID; implies gpu")
    internet: bool | None = Field(None, description="Network access; SSH machines and requirements need it")
    timeout_seconds: int | None = Field(None, description="Seconds before the run is stopped")
    args: list[str] | None = Field(None, description="Arguments passed to the workload")
    params: dict[str, str | int | float | bool] | None = Field(
        None, description="Parameters passed as --NAME VALUE and recorded with the results"
    )
    inputs: dict[str, str] | None = Field(
        None,
        description="ALIAS: an absolute local path, or kaggle:OWNER/SLUG[/VERSION], ssh:/PATH or "
        "job:JOB_ID[/PATH]; the workload reads its location from KGR_INPUT_<ALIAS>",
    )
    requirements: str | None = Field(
        None, description="A requirements file in the folder to install with pip; needs internet"
    )
    memory_limit: str | None = Field(None, description="Most memory a run may use, such as 8GiB")
    core_limit: float | None = Field(None, description="Most CPU cores a run may use, such as 2.5")

    def specs(self) -> list[JobSpec]:
        """The jobs, built by the code that builds the CLI's (workloads.workload_specs)."""
        options = self.model_dump(exclude={"path"})
        return workload_specs(
            Path(self.path), **{OPTION_NAMES.get(name, name): value for name, value in options.items()}
        )


# Reading -------------------------------------------------------------------------------------


def overview(agent: AgentClient, limit: Limit = 10) -> dict:
    """Start here: the worker, job counts by state and account, each account's slots and GPU time,
    what holds the slots, and up to limit jobs that wait on someone."""
    return agent.overview(limit=limit)


def status(
    agent: AgentClient,
    job_ids: JobIds = None,
    batch_id: BatchId = None,
    states: States = None,
    account: AccountId = None,
    resource: Resource = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> dict:
    """Jobs of a batch (in submission order), the given jobs, or all jobs (newest first), with counts
    over the whole selection, one page at a time; account and resource narrow any selection."""
    return agent.status(
        job_ids,
        batch_id=batch_id,
        states=states,
        account=account,
        resource=resource,
        limit=limit,
        offset=offset,
    )


def changes(
    agent: AgentClient,
    after: Annotated[int, Field(description="The cursor of the previous call; 0 at first")] = 0,
    batch_id: BatchId = None,
    limit: Limit = 20,
) -> dict:
    """The jobs that changed since the cursor after, each in its latest state; call again with the
    returned cursor while has_more is true."""
    return agent.changes(after=after, batch_id=batch_id, limit=limit)


def logs(
    agent: AgentClient,
    job_id: Annotated[str | None, Field(description="A job ID or unique prefix; or give batch_id")] = None,
    batch_id: Annotated[str | None, Field(description="A batch, for short tails of its jobs")] = None,
    states: States = None,
    tail: Annotated[int, Field(description="Most lines of each log, 1 to 500")] = 50,
    max_bytes: Annotated[
        int, Field(description="Most bytes of the answer, 1 to 65536; a batch's jobs share them")
    ] = 8192,
    refresh: Annotated[bool, Field(description="Fetch a fresh copy of a running job's log: remote")] = False,
    limit: Limit = 20,
    offset: Offset = 0,
) -> dict:
    """The end of a job's log, or of the logs of a batch's jobs (one page, in batch order), from the
    private log cache; states and the page apply to a batch only. A batch shows a running job's
    saved copy (with cached_at) or log null: ask for that job alone, or refresh, to read it now."""
    return agent.logs(
        job_id,
        batch_id=batch_id,
        states=states,
        tail=tail,
        max_bytes=max_bytes,
        refresh=refresh,
        limit=limit,
        offset=offset,
    )


def outputs(
    agent: AgentClient,
    job_id: JobId,
    limit: Annotated[int, Field(description="Most files listed, 1 to 100")] = 100,
    offset: Offset = 0,
) -> dict:
    """A job's downloaded files, as paths relative to root (its run folder) with their sizes, and
    the paths of its run log and job.json; files are not read."""
    return agent.outputs(job_id, limit=limit, offset=offset)


def accounts(agent: AgentClient, live: Live = False) -> dict:
    """The accounts in preference order (the first is the default), the failover and placement
    policies, each account's CPU and GPU slots used and free, GPU time left, and totals."""
    return agent.accounts(live=live)


def running(
    agent: AgentClient,
    resource: Resource = None,
    account: AccountId = None,
    live: Live = False,
) -> dict:
    """What holds each account's slots: this queue's runs, and runs started elsewhere (no job_id)."""
    return agent.running(resource, account=account, live=live)


def machines(agent: AgentClient, live: Live = False) -> dict:
    """Each SSH machine as the worker last read it: available memory, each GPU it may use (free and
    total memory, other processes on it, held by this queue), the reading's age, and the machine's
    cores, memory, CPU and Python from earlier runs."""
    return agent.machines(live=live)


def estimate(
    agent: AgentClient,
    workload: Annotated[
        Workload | None, Field(description="A workload, as for submit; or give job_id")
    ] = None,
    job_id: Annotated[str | None, Field(description="A queued job's ID or unique prefix")] = None,
    account: AccountId = None,
    limit: Limit = 20,
) -> dict:
    """What earlier runs say a workload's jobs, or a queued job, would take on each account that can
    run them, and when they could start and finish there. Queues nothing."""
    return agent.estimate(workload and workload.specs(), job_id=job_id, account=account, limit=limit)


def wait(
    agent: AgentClient,
    job_ids: JobIds = None,
    batch_id: BatchId = None,
    timeout: Annotated[float, Field(description="Seconds to wait at most, 0 to 86400")] = 300,
    downloads: Annotated[bool, Field(description="Also wait until outputs are downloaded")] = True,
    limit: Limit = 20,
) -> dict:
    """Block until the selected jobs settle (finished, blocked or needing attention) or timeout
    seconds pass, then return their status; a timeout is not an error: check timed_out."""
    return agent.wait(job_ids, batch_id=batch_id, timeout=timeout, downloads=downloads, limit=limit)


def cleanup_report(
    agent: AgentClient,
    older_than_days: Annotated[float, Field(description="Days since a job finished")] = 7,
    account: AccountId = None,
    local: Annotated[bool, Field(description="Include the local state directory")] = True,
    remote: Annotated[bool, Field(description="Ask the accounts for what is on them: remote")] = True,
    limit: Limit = 20,
) -> dict:
    """What the runner left behind and what could be deleted, with sizes and reasons. Deletes
    nothing: deleting is the user's decision, with `compute-runner cleanup --delete`."""
    return agent.cleanup(
        older_than_days=older_than_days, account=account, local=local, remote=remote, limit=limit
    )


# Changing work ------------------------------------------------------------------------------


def submit(
    agent: AgentClient,
    workload: Annotated[Workload, Field(description="What to run, and its overrides")],
    request_key: RequestKey,
    account: Annotated[
        str | None, Field(description="An account ID from accounts; default: the first")
    ] = None,
    dry_run: Annotated[
        bool, Field(description="Only list what would be uploaded and the estimates; queue nothing")
    ] = False,
) -> dict:
    """Queue a workload's jobs on an account, all or none; they use that account's compute. Each job's
    run folder is fixed now and returned as run_dir; the worker fills it."""
    specs = workload.specs()
    if dry_run:
        return agent.preview(specs, account=account)
    return agent.submit(specs, request_key=request_key, account=account)


def retry(
    agent: AgentClient,
    request_key: RequestKey,
    job_ids: JobIds = None,
    batch_id: BatchId = None,
    states: States = None,
    account: Annotated[str | None, Field(description="An account ID; default: each job's own")] = None,
) -> dict:
    """Run finished or blocked jobs' saved code again as new jobs, when the user wants a rerun; with
    batch_id and states ["failed"], a batch's failures. All are queued together, or none."""
    return agent.retry(job_ids, request_key=request_key, account=account, batch_id=batch_id, states=states)


def continue_run(
    agent: AgentClient,
    job_id: JobId,
    request_key: RequestKey,
    account: Annotated[str | None, Field(description="An account ID; default: the job's own")] = None,
) -> dict:
    """Resume a stopped resumable job from its verified checkpoint, as the next run of its experiment."""
    return agent.continue_run(job_id, request_key=request_key, account=account)


def move(
    agent: AgentClient,
    account: Annotated[str, Field(description="The target account ID, from accounts")],
    job_ids: JobIds = None,
    batch_id: BatchId = None,
    transfer: Annotated[
        bool, Field(description="Allow copying datasets the target account cannot read to it")
    ] = False,
    limit: Limit = 20,
) -> dict:
    """Move jobs that have not been submitted yet to another account; submitted and finished ones
    stay. The user approves each call: a move may copy private data to the other account."""
    return agent.move(job_ids, batch_id=batch_id, account=account, transfer=transfer, limit=limit)


def cancel(agent: AgentClient, job_ids: JobIds = None, batch_id: BatchId = None, limit: Limit = 20) -> dict:
    """Cancel pending jobs, or ask the providers to stop running ones; a batch's finished jobs are
    left alone. The user approves each call. not_cancelled lists jobs that could not be cancelled."""
    return agent.cancel(job_ids, batch_id=batch_id, limit=limit)


# Hints (see the module's docstring) for tools that read local state, that may ask a provider now
# (live, refresh, remote), and that change work.
LOCAL = dict(read_only_hint=True, open_world_hint=False)
REMOTE = dict(read_only_hint=True, open_world_hint=True)
ADDS = dict(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)
STOPS = ADDS | dict(destructive_hint=True)
# Claude Code asks the user before every call of a tool listed with this.
ASK = {"anthropic/requiresUserInteraction": True}

# (tool, hints, meta): the tools in the order clients list them.
TOOLS = (
    (overview, LOCAL, None),
    (status, LOCAL, None),
    (changes, LOCAL, None),
    (logs, REMOTE, None),
    (outputs, LOCAL, None),
    (accounts, REMOTE, None),
    (running, REMOTE, None),
    (machines, REMOTE, None),
    (estimate, LOCAL, None),
    (wait, LOCAL, None),
    (cleanup_report, REMOTE, None),
    (submit, ADDS, None),
    (retry, ADDS, None),
    (continue_run, ADDS, None),
    (move, ADDS, ASK),
    (cancel, STOPS, ASK),
)


def server(state_dir: Path | None = None) -> MCPServer:
    """An MCP server of the agent tools over the queue in state_dir (default: the configured one)."""
    if MCPServer is None:
        raise ValueError("The MCP server needs the mcp extra: pip install 'compute-runner[mcp]'")
    found = MCPServer("compute-runner", instructions=INSTRUCTIONS)
    for tool, hints, meta in TOOLS:
        found.add_tool(
            _answering(tool, state_dir),
            annotations=ToolAnnotations(**hints),
            meta=meta,
            structured_output=False,
        )
    return found


def _answering(tool, state_dir):
    """tool as the SDK registers it: without its agent parameter, which every call fills with a
    fresh AgentClient, and with the agent's errors as tool errors whose text is the message alone
    (a ToolError's would start "Error executing tool NAME")."""
    signature = inspect.signature(tool, eval_str=True)

    @functools.wraps(tool)
    def call(**arguments):
        try:
            return tool(Client(state_dir=state_dir).agent(), **arguments)
        except ERRORS as error:
            return CallToolResult(
                content=[TextContent(type="text", text=error_message(error))], is_error=True
            )

    call.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])
    return call


def serve(state_dir: Path | None = None) -> None:
    """Answer MCP requests on standard input and output until the client closes them."""
    server(state_dir).run("stdio")

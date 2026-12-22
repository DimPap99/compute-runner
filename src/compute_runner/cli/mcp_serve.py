"""The agent tools for MCP clients (see mcp_server), as a command."""

from __future__ import annotations

import typer


def mcp(ctx: typer.Context):
    """Serve the agent tools over MCP on standard input and output, for clients such as Claude Code.

    Register it once, for every project, with:
    claude mcp add --transport stdio --scope user compute-runner -- /full/path/to/compute-runner mcp.
    Needs the mcp extra: pip install 'compute-runner[mcp]'.
    """
    from ..mcp_server import serve  # Loads the MCP SDK only for this command.

    serve(ctx.find_root().params["state_dir"])

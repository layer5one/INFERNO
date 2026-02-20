"""
MCP Bridge — connects MCP servers to the tool registry used by LangGraph nodes.

Two modes:
  use_mcp=False → imports and uses MCP server functions directly as Python callables
                  (fast, no subprocess, used for Phase 1)
  use_mcp=True  → starts MCP servers as subprocesses via langchain-mcp-adapters
                  (proper MCP protocol, used for Phase 2+)
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path

_log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).parent.parent.parent


async def build_tool_registry(use_mcp: bool = True) -> dict[str, callable]:
    """
    Returns {tool_name: async callable}.
    Each callable accepts keyword args and returns a dict with at least {"success": bool}.
    """
    if use_mcp:
        return await _build_mcp_registry()
    return _build_direct_registry()


def _build_direct_registry() -> dict[str, callable]:
    """Import MCP server functions directly — no subprocess overhead."""
    from mcp_servers.filesystem.server import (
        read_file, write_file, list_directory, create_directory
    )
    from mcp_servers.sandbox.server import run_code

    return {
        "read_file": read_file,
        "write_file": write_file,
        "list_directory": list_directory,
        "create_directory": create_directory,
        "run_code": run_code,
    }


async def _build_mcp_registry() -> dict[str, callable]:
    """
    Start MCP servers as subprocesses and expose their tools via langchain-mcp-adapters.
    Falls back to direct mode if MCP startup fails.
    """
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        _FS_SERVER = _REPO_ROOT / "mcp_servers" / "filesystem" / "server.py"
        _SB_SERVER = _REPO_ROOT / "mcp_servers" / "sandbox" / "server.py"

        client_config = {
            "filesystem": {
                "command": sys.executable,
                "args": [str(_FS_SERVER)],
                "transport": "stdio",
            },
            "sandbox": {
                "command": sys.executable,
                "args": [str(_SB_SERVER)],
                "transport": "stdio",
            },
        }

        client = MultiServerMCPClient(client_config)
        lc_tools = await client.get_tools()

        registry: dict[str, callable] = {}
        for tool in lc_tools:
            # Strip "mcp_" prefix that our tools use for MCP registration
            name = tool.name[4:] if tool.name.startswith("mcp_") else tool.name
            registry[name] = tool.ainvoke

        # TODO (Phase 2): MultiServerMCPClient requires async context manager lifecycle.
        # The registry caller should manage __aenter__/__aexit__ properly.
        # For now, storing the client object keeps it from GC but does not
        # guarantee clean subprocess shutdown. Acceptable for Phase 1 (use_mcp=False).
        registry["_mcp_client"] = client
        return registry

    except Exception as e:
        _log.warning("MCP subprocess startup failed (%s), falling back to direct mode", e)
        return _build_direct_registry()

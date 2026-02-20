"""Filesystem MCP server — safe file operations within allowed paths."""
from __future__ import annotations
import json
import os
from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("filesystem")

# Default allowed paths — overridden by ALLOWED_PATHS env var or per-call arg
_ALLOWED_PATHS: list[str] = json.loads(
    os.environ.get("ALLOWED_PATHS", '["/home/taylo/workspace", "/tmp/jaraxxus"]')
)


def is_allowed_path(path: str, allowed_paths: list[str] | None = None) -> bool:
    """Return True only if the resolved path is under an allowed root."""
    roots = allowed_paths or _ALLOWED_PATHS
    try:
        resolved = str(Path(path).resolve())
        for root in roots:
            root_resolved = str(Path(root).resolve())
            if resolved == root_resolved or resolved.startswith(root_resolved + os.sep):
                return True
        return False
    except Exception:
        return False


async def read_file(path: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": "Path not allowed"}
    try:
        p = Path(path).resolve()
        if not is_allowed_path(str(p), allowed_paths):
            return {"success": False, "error": "Path not allowed"}
        content = p.read_text()
        return {"success": True, "content": content}
    except FileNotFoundError:
        return {"success": False, "error": "File not found"}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def write_file(path: str, content: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": "Path not allowed"}
    try:
        p = Path(path).resolve()
        if not is_allowed_path(str(p), allowed_paths):
            return {"success": False, "error": "Path not allowed"}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return {"success": True, "path": str(p)}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def list_directory(path: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": "Path not allowed"}
    try:
        p = Path(path).resolve()
        if not is_allowed_path(str(p), allowed_paths):
            return {"success": False, "error": "Path not allowed"}
        entries = [
            {
                "name": e.name,
                "type": "dir" if e.is_dir() else "file",
                "size": e.stat().st_size if e.is_file() else 0,
            }
            for e in p.iterdir()
        ]
        return {"success": True, "entries": entries}
    except FileNotFoundError:
        return {"success": False, "error": "Directory not found"}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def create_directory(path: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": "Path not allowed"}
    try:
        # For non-existent paths, resolve as far as possible then check the parent
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        resolved = p.resolve()
        if not is_allowed_path(str(resolved), allowed_paths):
            # Directory was created outside allowed path — remove it
            import shutil
            shutil.rmtree(str(resolved), ignore_errors=True)
            return {"success": False, "error": "Path not allowed"}
        return {"success": True, "path": str(resolved)}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── MCP tool registrations (used when running as MCP server process) ──────────

@mcp.tool()
async def mcp_read_file(path: str) -> str:
    result = await read_file(path)
    return str(result)

@mcp.tool()
async def mcp_write_file(path: str, content: str) -> str:
    result = await write_file(path, content)
    return str(result)

@mcp.tool()
async def mcp_list_directory(path: str) -> str:
    result = await list_directory(path)
    return str(result)

@mcp.tool()
async def mcp_create_directory(path: str) -> str:
    result = await create_directory(path)
    return str(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")

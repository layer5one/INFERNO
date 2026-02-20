"""Forge persister — writes validated tool code to disk and registers it."""
from __future__ import annotations
import logging
from pathlib import Path

from jaraxxus.forge.manifest import Manifest
from jaraxxus.forge.spec import ToolSpec
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor

_log = logging.getLogger(__name__)


async def persist_tool(
    spec: ToolSpec,
    code: str,
    manifest: Manifest,
    registry: CapabilityRegistry,
    mcp_root: str | Path = "mcp_servers",
) -> dict:
    """Write tool to disk, update manifest, register in CapabilityRegistry."""
    mcp_root = Path(mcp_root)
    tool_dir = mcp_root / spec.name
    tool_dir.mkdir(parents=True, exist_ok=True)
    server_path = tool_dir / "server.py"

    # Write code
    server_path.write_text(code)
    _log.info("Forge persisted: %s -> %s", spec.name, server_path)

    # Update manifest
    func_names = [f.name for f in spec.functions]
    existing = manifest.get(spec.name)
    if existing and existing.get("type") == "forged":
        # EXTEND mode — add new functions
        new_funcs = [f for f in func_names if f not in existing.get("functions", [])]
        if new_funcs:
            manifest.extend_tool(spec.name, new_funcs)
    else:
        # CREATE mode
        manifest.add_tool(
            name=spec.name,
            tool_type="forged",
            path=str(server_path),
            functions=func_names,
            description=spec.description,
            source_docs=[spec.reference_docs] if spec.reference_docs else [],
        )

    # Register in CapabilityRegistry
    registry.register(CapabilityDescriptor(
        name=spec.name,
        description=spec.description,
        capability_tags=[],
        specialist_node="orchestrator",
        metadata={"forged": True, "functions": func_names},
    ))

    # Phase 4: Send manifest snapshot to Pi (non-fatal if offline)
    try:
        import httpx
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                "http://192.168.1.27:8082/snapshot",
                json={"manifest": manifest.all_tools()},
            )
            _log.info("Manifest snapshot sent to Pi after forge")
    except Exception:
        pass  # Pi offline is non-fatal

    return {"success": True, "path": str(server_path)}

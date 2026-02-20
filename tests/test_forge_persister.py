"""Tests for the Forge persister — writes validated tools to disk."""
import pytest
from pathlib import Path
from jaraxxus.forge.persister import persist_tool
from jaraxxus.forge.manifest import Manifest
from jaraxxus.forge.spec import ToolSpec, FunctionSpec
from jaraxxus.tools.registry import CapabilityRegistry


@pytest.mark.asyncio
async def test_persist_creates_directory_and_file(tmp_path):
    manifest = Manifest(path=tmp_path / "manifest.json")
    registry = CapabilityRegistry()
    spec = ToolSpec(
        name="test_tool", description="A test",
        functions=[FunctionSpec(name="f", description="d", args={}, returns="str")],
    )
    code = "async def f(): return {'success': True}"
    result = await persist_tool(
        spec=spec, code=code,
        manifest=manifest, registry=registry,
        mcp_root=tmp_path / "mcp_servers",
    )
    assert result["success"] is True
    assert (tmp_path / "mcp_servers" / "test_tool" / "server.py").exists()
    assert manifest.get("test_tool") is not None
    assert registry.get("test_tool") is not None


@pytest.mark.asyncio
async def test_persist_extend_adds_to_existing(tmp_path):
    manifest = Manifest(path=tmp_path / "manifest.json")
    registry = CapabilityRegistry()
    # First forge
    spec1 = ToolSpec(
        name="t", description="d",
        functions=[FunctionSpec(name="f1", description="d", args={}, returns="str")],
    )
    await persist_tool(spec=spec1, code="async def f1(): pass",
                       manifest=manifest, registry=registry,
                       mcp_root=tmp_path / "mcp_servers")
    # Extend
    spec2 = ToolSpec(
        name="t", description="d",
        functions=[FunctionSpec(name="f1", description="d", args={}, returns="str"),
                   FunctionSpec(name="f2", description="d", args={}, returns="str")],
    )
    await persist_tool(spec=spec2, code="async def f1(): pass\nasync def f2(): pass",
                       manifest=manifest, registry=registry,
                       mcp_root=tmp_path / "mcp_servers")
    entry = manifest.get("t")
    assert "f2" in entry["functions"]

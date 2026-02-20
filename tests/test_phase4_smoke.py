"""Phase 4 smoke tests — verify Forge pipeline components work together."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from jaraxxus.forge.spec import ToolSpec, FunctionSpec, validate_spec
from jaraxxus.forge.manifest import Manifest
from jaraxxus.tools.registry import CapabilityRegistry


def test_forge_spec_roundtrip():
    spec = ToolSpec(
        name="test", description="test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "str"}, returns="str")],
        dependencies=["httpx"],
    )
    d = spec.to_dict()
    spec2 = ToolSpec.from_dict(d)
    assert spec2.name == spec.name
    assert spec2.functions[0].name == "f"
    assert spec2.dependencies == ["httpx"]


def test_manifest_survives_restart(tmp_path):
    path = tmp_path / "manifest.json"
    m = Manifest(path=path)
    m.add_tool(name="forged_tool", tool_type="forged",
               path="mcp_servers/forged_tool/server.py",
               functions=["do_thing"], description="test")
    m2 = Manifest(path=path)
    assert m2.get("forged_tool") is not None
    assert m2.get("filesystem") is not None  # builtins preserved


@pytest.mark.asyncio
async def test_validator_catches_bad_code():
    from jaraxxus.forge.validator import validate_tool_code
    result = await validate_tool_code("import sys; sys.exit(1)")
    assert result["valid"] is False


@pytest.mark.asyncio
async def test_alexandria_roundtrip(tmp_path):
    from jaraxxus.memory.alexandria import AlexandriaStore
    store = AlexandriaStore(path=str(tmp_path / "alex"))
    await store.store_doc("test", "1.0", "API", "GET /api/v2/robot/state returns JSON")
    results = await store.query("robot state", top_k=1)
    assert len(results) == 1
    assert "robot" in results[0]["content"]
    store.close()


def test_delegate_routes_to_forge_for_unknown_tool():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(llm=MagicMock(), tools={}, config=Config())
    state = {
        "current_plan": [{"step": 1, "tool": "totally_new_tool", "args": {}}],
        "active_step_index": 0,
        "messages": [],
    }
    assert factory.delegate_node(state) == "forge"


def test_graph_has_forge_node():
    from jaraxxus.agent.graph import build_graph
    from jaraxxus.config import Config
    graph = build_graph(llm=MagicMock(), tools={}, config=Config())
    node_names = list(graph.get_graph().nodes.keys())
    assert "forge" in node_names


@pytest.mark.asyncio
async def test_persister_create_and_extend(tmp_path):
    from jaraxxus.forge.persister import persist_tool
    manifest = Manifest(path=tmp_path / "manifest.json")
    registry = CapabilityRegistry()
    spec = ToolSpec(
        name="smoke_tool", description="Smoke test",
        functions=[FunctionSpec(name="greet", description="say hi", args={}, returns="str")],
    )
    result = await persist_tool(
        spec=spec, code="async def greet(): return {'success': True}",
        manifest=manifest, registry=registry,
        mcp_root=tmp_path / "mcp_servers",
    )
    assert result["success"] is True
    assert registry.get("smoke_tool") is not None
    # Extend
    spec2 = ToolSpec(
        name="smoke_tool", description="Smoke test",
        functions=[
            FunctionSpec(name="greet", description="say hi", args={}, returns="str"),
            FunctionSpec(name="farewell", description="say bye", args={}, returns="str"),
        ],
    )
    await persist_tool(
        spec=spec2, code="async def greet(): pass\nasync def farewell(): pass",
        manifest=manifest, registry=registry,
        mcp_root=tmp_path / "mcp_servers",
    )
    entry = manifest.get("smoke_tool")
    assert "farewell" in entry["functions"]


@pytest.mark.asyncio
async def test_docs_fetcher_returns_content():
    from jaraxxus.tools.docs_fetcher import fetch_docs
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "# API Docs\nSome documentation content here."
    mock_resp.raise_for_status = MagicMock()
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)
        result = await fetch_docs("http://192.168.1.50/api")
    assert "API Docs" in result

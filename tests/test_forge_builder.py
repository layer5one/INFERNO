"""Tests for the Forge builder — generates MCP server code via Node B."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from jaraxxus.forge.spec import ToolSpec, FunctionSpec
from jaraxxus.forge.builder import build_tool_code, _build_prompt


def test_build_prompt_includes_spec():
    spec = ToolSpec(
        name="test_tool", description="A test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "str"}, returns="str")],
    )
    prompt = _build_prompt(spec)
    assert "test_tool" in prompt
    assert "FastMCP" in prompt
    assert "f" in prompt


def test_build_prompt_includes_reference_docs():
    spec = ToolSpec(
        name="t", description="d",
        functions=[FunctionSpec(name="f", description="d", args={}, returns="str")],
        reference_docs="GET /api/v2/robot/state returns JSON...",
    )
    prompt = _build_prompt(spec)
    assert "GET /api/v2/robot/state" in prompt


@pytest.mark.asyncio
async def test_build_tool_code_returns_source():
    from jaraxxus.config import Config
    spec = ToolSpec(
        name="test_tool", description="A test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "str"}, returns="str")],
    )
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "from mcp.server.fastmcp import FastMCP\nmcp = FastMCP('test')"}}]
    }
    mock_resp.raise_for_status = MagicMock()
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        code = await build_tool_code(spec, config=Config())
    assert code is not None
    assert "FastMCP" in code


@pytest.mark.asyncio
async def test_build_tool_code_returns_none_on_failure():
    from jaraxxus.config import Config
    spec = ToolSpec(name="t", description="d",
                    functions=[FunctionSpec(name="f", description="d", args={}, returns="str")])
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("Node B offline")
        )
        code = await build_tool_code(spec, config=Config())
    assert code is None

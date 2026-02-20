import pytest
from jaraxxus.tools.mcp_bridge import build_tool_registry

@pytest.mark.asyncio
async def test_build_tool_registry_returns_dict():
    """Tool registry should return a dict of tool_name -> callable."""
    registry = await build_tool_registry(use_mcp=False)
    assert isinstance(registry, dict)
    assert len(registry) > 0

@pytest.mark.asyncio
async def test_fallback_tools_present():
    """Fallback (non-MCP) tools must include read_file, write_file, run_code, list_directory."""
    registry = await build_tool_registry(use_mcp=False)
    assert "read_file" in registry
    assert "write_file" in registry
    assert "run_code" in registry
    assert "list_directory" in registry

@pytest.mark.asyncio
async def test_fallback_read_file_works(tmp_path):
    registry = await build_tool_registry(use_mcp=False)
    p = tmp_path / "test.txt"
    p.write_text("bridge test")
    result = await registry["read_file"](path=str(p), allowed_paths=[str(tmp_path)])
    assert result["success"] is True
    assert result["content"] == "bridge test"

@pytest.mark.asyncio
async def test_fallback_run_code_works(tmp_path):
    registry = await build_tool_registry(use_mcp=False)
    result = await registry["run_code"](
        code='print("from registry")',
        language="python",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is True
    assert "from registry" in result["stdout"]

@pytest.mark.asyncio
async def test_registry_callables_are_async(tmp_path):
    """All tools in the registry should be async (coroutine functions)."""
    import inspect
    registry = await build_tool_registry(use_mcp=False)
    for name, fn in registry.items():
        assert inspect.iscoroutinefunction(fn), f"{name} is not an async function"

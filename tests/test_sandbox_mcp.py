import pytest
from mcp_servers.sandbox.server import run_code

@pytest.mark.asyncio
async def test_run_python_success(tmp_path):
    result = await run_code(
        code='print("hello")',
        language="python",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is True
    assert "hello" in result["stdout"]
    assert result["returncode"] == 0

@pytest.mark.asyncio
async def test_run_python_failure(tmp_path):
    result = await run_code(
        code="raise ValueError('boom')",
        language="python",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is False
    assert result["returncode"] != 0
    assert "ValueError" in result["stderr"]

@pytest.mark.asyncio
async def test_run_bash(tmp_path):
    result = await run_code(
        code="echo 'bash works'",
        language="bash",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is True
    assert "bash works" in result["stdout"]

@pytest.mark.asyncio
async def test_timeout_enforced(tmp_path):
    result = await run_code(
        code="import time; time.sleep(60)",
        language="python",
        working_dir=str(tmp_path),
        timeout=2,
    )
    assert result["success"] is False
    assert "timeout" in result["error"].lower()

@pytest.mark.asyncio
async def test_unsupported_language(tmp_path):
    result = await run_code(
        code="x = 1",
        language="cobol",
        working_dir=str(tmp_path),
        timeout=5,
    )
    assert result["success"] is False
    assert "unsupported" in result["error"].lower()

@pytest.mark.asyncio
async def test_working_dir_used(tmp_path):
    """Code should run with cwd set to working_dir."""
    result = await run_code(
        code="import os; print(os.getcwd())",
        language="python",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is True
    assert str(tmp_path) in result["stdout"]

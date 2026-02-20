"""Tests for the Forge validator — sandbox validation of generated code."""
import pytest
from jaraxxus.forge.validator import validate_tool_code


@pytest.mark.asyncio
async def test_validate_valid_code():
    code = '''
from __future__ import annotations
async def scan_network(subnet: str = "192.168.1.0/24") -> dict:
    return {"success": True, "result": [{"ip": "192.168.1.1", "mac": "aa:bb:cc:dd:ee:ff"}]}
'''
    result = await validate_tool_code(code, test_inputs={"subnet": "192.168.1.0/24"})
    assert result["valid"] is True


@pytest.mark.asyncio
async def test_validate_syntax_error():
    code = "def broken(:\n    pass"
    result = await validate_tool_code(code)
    assert result["valid"] is False
    assert "syntax" in result["error"].lower() or "invalid" in result["error"].lower()


@pytest.mark.asyncio
async def test_validate_import_error():
    code = "import nonexistent_library_xyz_12345\ndef f(): pass"
    result = await validate_tool_code(code)
    assert result["valid"] is False
    assert "error" in result


@pytest.mark.asyncio
async def test_validate_runtime_error():
    code = "raise RuntimeError('deliberate crash')"
    result = await validate_tool_code(code)
    assert result["valid"] is False
    assert "deliberate crash" in result.get("error", "")

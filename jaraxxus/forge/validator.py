"""Forge validator — sandbox validation of generated MCP server code.

Validates:
  1. Syntax check (compile)
  2. Import check (exec in subprocess)
  3. Dry-run with test inputs (if provided)
"""
from __future__ import annotations
import ast
import logging
from mcp_servers.sandbox.server import run_code

_log = logging.getLogger(__name__)


def _extract_error(result: dict) -> str:
    """Extract the most useful error message from a run_code result."""
    stderr = result.get("stderr", "").strip()
    error = result.get("error", "").strip()
    # Prefer stderr when it contains meaningful detail; fall back to error
    if stderr:
        return stderr
    return error


async def validate_tool_code(
    code: str,
    test_inputs: dict | None = None,
    timeout: int = 15,
) -> dict:
    """Validate tool code in sandbox. Returns {"valid": bool, "error": str}."""
    # Step 1: Syntax check via compile
    try:
        compile(code, "<forge>", "exec")
    except SyntaxError as e:
        return {"valid": False, "error": f"Syntax error: {e}"}

    # Step 2: Import check — run the code in a subprocess
    import_test = code + "\nprint('__FORGE_IMPORT_OK__')"
    result = await run_code(import_test, language="python", timeout=timeout)
    if not result.get("success"):
        return {
            "valid": False,
            "error": _extract_error(result),
        }
    if "__FORGE_IMPORT_OK__" not in result.get("stdout", ""):
        return {
            "valid": False,
            "error": f"Import check: unexpected output: {result.get('stderr', '')}",
        }

    # Step 3: Dry-run with test inputs (if provided)
    if test_inputs:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            pass  # already caught above
        else:
            func_names = [
                node.name for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not node.name.startswith("mcp_")
                and not node.name.startswith("_")
            ]
            if func_names:
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in test_inputs.items())
                test_code = code + f"""
import asyncio
async def __forge_test__():
    result = await {func_names[0]}({args_str})
    print("__FORGE_TEST_OK__", type(result).__name__)
asyncio.run(__forge_test__())
"""
                test_result = await run_code(test_code, language="python", timeout=timeout)
                if not test_result.get("success"):
                    return {
                        "valid": False,
                        "error": f"Dry-run failed: {_extract_error(test_result)}",
                    }

    return {"valid": True, "error": ""}

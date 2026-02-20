"""Sandbox MCP server — subprocess code execution with timeout."""
from __future__ import annotations
import asyncio
import os
import shutil
import signal
import sys
import tempfile
import uuid
from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("sandbox")

SUPPORTED_LANGUAGES = {
    "python": [sys.executable],
    "bash": ["bash"],
    "sh": ["sh"],
}


async def run_code(
    code: str,
    language: str = "python",
    working_dir: str | None = None,
    timeout: int = 30,
) -> dict:
    """Execute code in a subprocess with timeout, process group kill, and output limits."""
    lang = language.lower()
    if lang not in SUPPORTED_LANGUAGES:
        return {
            "success": False,
            "error": f"Unsupported language: {lang}",
            "returncode": -1,
            "stdout": "",
            "stderr": "",
        }

    MAX_OUTPUT = 100_000  # 100KB per stream

    auto_tmp: str | None = None
    if working_dir:
        cwd = Path(working_dir)
        cwd.mkdir(parents=True, exist_ok=True)
    else:
        auto_tmp = tempfile.mkdtemp()
        cwd = Path(auto_tmp)

    interpreter = SUPPORTED_LANGUAGES[lang]
    script: Path | None = None

    try:
        if lang == "python":
            script = cwd / f"_jaraxxus_{uuid.uuid4().hex}.py"
            script.write_text(code)
            cmd = interpreter + [str(script)]
        else:
            cmd = interpreter + ["-c", code]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # own process group for clean kill
        )

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.communicate()
            return {
                "success": False,
                "error": f"Execution timeout ({timeout}s)",
                "returncode": -1,
                "stdout": "",
                "stderr": "",
            }

        stdout = stdout_b[:MAX_OUTPUT].decode(errors="replace")
        stderr = stderr_b[:MAX_OUTPUT].decode(errors="replace")
        if len(stdout_b) > MAX_OUTPUT:
            stdout += f"\n[... truncated at {MAX_OUTPUT} bytes ...]"
        if len(stderr_b) > MAX_OUTPUT:
            stderr += f"\n[... truncated at {MAX_OUTPUT} bytes ...]"

        success = proc.returncode == 0
        return {
            "success": success,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "error": "" if success else f"Process exited with code {proc.returncode}",
        }

    except Exception as e:
        return {"success": False, "error": str(e), "returncode": -1, "stdout": "", "stderr": ""}

    finally:
        if script and script.exists():
            script.unlink(missing_ok=True)
        if auto_tmp:
            shutil.rmtree(auto_tmp, ignore_errors=True)


@mcp.tool()
async def mcp_run_code(
    code: str,
    language: str = "python",
    working_dir: str = "/tmp/jaraxxus",
    timeout: int = 30,
) -> str:
    result = await run_code(code, language, working_dir, timeout)
    return str(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")

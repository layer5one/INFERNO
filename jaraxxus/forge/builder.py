"""Forge builder — generates MCP server code via Node B (Qwen-Coder).

The orchestrator provides a ToolSpec. This module constructs a focused prompt
and sends it to Node B for code generation. Returns raw Python source or None.
"""
from __future__ import annotations
import logging

import httpx
from jaraxxus.config import Config
from jaraxxus.forge.spec import ToolSpec
from jaraxxus.identity import build_coder_prompt

_log = logging.getLogger(__name__)
_TIMEOUT = 60.0

_BOILERPLATE_EXAMPLE = '''
from __future__ import annotations
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("{name}")


async def {func_name}({args_sig}) -> dict:
    """Implement the tool logic here."""
    # ... implementation ...
    return {{"success": True, "result": "..."}}


@mcp.tool()
async def mcp_{func_name}({args_sig}) -> str:
    result = await {func_name}({args_pass})
    return str(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


def _build_prompt(spec: ToolSpec, boilerplate: str = _BOILERPLATE_EXAMPLE) -> str:
    """Construct the prompt for Node B from a ToolSpec."""
    functions_desc = ""
    for f in spec.functions:
        args_str = ", ".join(f"{k}: {v}" for k, v in f.args.items())
        functions_desc += f"\n- {f.name}({args_str}) -> {f.returns}: {f.description}"

    parts = [
        build_coder_prompt(),
        f"\nWrite a complete FastMCP server for: {spec.name}",
        f"Description: {spec.description}",
        f"Functions to implement:{functions_desc}",
    ]
    if spec.dependencies:
        parts.append(f"Allowed imports: {', '.join(spec.dependencies)}")
    if spec.constraints:
        parts.append(f"Constraints: {'; '.join(spec.constraints)}")
    if spec.reference_docs:
        parts.append(f"\nAPI Reference:\n{spec.reference_docs[:3000]}")
    parts.append(f"\nFollow this FastMCP pattern:\n{boilerplate}")
    parts.append("\nOutput ONLY the complete server.py file. No commentary.")
    return "\n".join(parts)


async def build_tool_code(spec: ToolSpec, config: Config) -> str | None:
    """Send spec to Node B for code generation. Returns source code or None."""
    prompt = _build_prompt(spec)
    coder = config.models.get("coder", config.models["orchestrator"])
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(
                f"{coder.url}/chat/completions",
                json={
                    "model": coder.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": coder.temperature,
                    "max_tokens": coder.max_tokens,
                },
                headers={"Authorization": f"Bearer {coder.api_key}"},
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            # Strip markdown fences if present
            if content.startswith("```"):
                lines = content.split("\n")
                lines = [l for l in lines if not l.startswith("```")]
                content = "\n".join(lines)
            return content.strip()
    except Exception as e:
        _log.warning("Forge build failed: %s", e)
        return None

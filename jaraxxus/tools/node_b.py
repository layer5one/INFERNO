"""Node B async client — Qwen2.5-Coder-14B on AM5 RTX 4070Ti Super."""
from __future__ import annotations
import logging
import httpx
from jaraxxus.config import Config

_log = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "http://192.168.1.69:8081/v1"
_DEFAULT_MODEL = "qwen-coder"
_CODER_SYSTEM = (
    "You are a code synthesis engine. Output ONLY code. "
    "No explanation. No preamble. No apology. No markdown fences. "
    "Just correct, efficient, production-quality code."
)


async def node_b_health_check(endpoint: str) -> bool:
    """Ping Node B health endpoint. Returns True if reachable."""
    try:
        base = endpoint.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{base}/health")
            return r.status_code == 200
    except Exception:
        return False


async def node_b_generate(
    prompt: str,
    language: str = "python",
    config: Config | None = None,
) -> dict:
    """Generate code on Node B. Returns {success, result, node} or {success, error, node}."""
    endpoint = _DEFAULT_ENDPOINT
    model_name = _DEFAULT_MODEL
    if config is not None:
        coder = config.models.get("coder")
        if coder:
            endpoint = coder.url
            model_name = coder.model
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{endpoint}/chat/completions",
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": _CODER_SYSTEM},
                        {"role": "user", "content": f"Write {language} code: {prompt}"},
                    ],
                    "temperature": 0.05,
                    "max_tokens": 8192,
                },
            )
            resp.raise_for_status()
            code = resp.json()["choices"][0]["message"]["content"]
            return {"success": True, "result": code, "node": "node_b"}
    except Exception as e:
        _log.warning("Node B generate failed: %s", e)
        return {"success": False, "error": str(e), "node": "node_b"}

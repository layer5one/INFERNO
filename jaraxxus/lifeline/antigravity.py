"""Lifeline Level 3 — Internal Insight Generator (Self-Host Local Llama)."""
from __future__ import annotations
import asyncio
import logging
import httpx

_log = logging.getLogger(__name__)
_TIMEOUT = 120.0


async def invoke_antigravity(prompt: str) -> str | None:
    """Run an internal reflection loop against the host model to bypass the broken Gemini CLI."""
    try:
        # Ping the Node A Orchestrator locally
        url = "http://127.0.0.1:8080/v1/chat/completions"
        payload = {
            "model": "Nemotron-3-Nano-30B-A3B-Q8_0.gguf",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4
        }
        
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            
            if "choices" in data and len(data["choices"]) > 0:
                 return data["choices"][0]["message"]["content"].strip()
            
            _log.warning("Local Insight returned empty choices.")
            return None
            
    except httpx.TimeoutException:
        _log.warning("Local Insight: Request timed out after %ss", _TIMEOUT)
        return None
    except Exception as e:
        _log.warning("Local Insight failed to query endpoint: %s", e)
        return None

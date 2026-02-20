"""Documentation fetcher — read-only HTTP GET for library/API docs.

Used by the Forge pipeline's SPEC phase to research APIs before generating tool specs.
Enforces read-only constraint: only GET requests, never POST/PUT/DELETE.
"""
from __future__ import annotations
import logging

import httpx

_log = logging.getLogger(__name__)

MAX_CONTENT_SIZE = 50_000  # 50KB max per fetch
_TIMEOUT = 15.0


async def fetch_docs(url: str) -> str | None:
    """Fetch documentation from a URL. Returns content string or None on failure."""
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            content = resp.text
            if len(content) > MAX_CONTENT_SIZE:
                content = content[:MAX_CONTENT_SIZE] + "\n[... truncated ...]"
            return content
    except Exception as e:
        _log.warning("Docs fetch failed for %s: %s", url, e)
        return None

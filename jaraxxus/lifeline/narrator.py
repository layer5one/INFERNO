"""Lifeline Level 4 — The Narrator (Claude Code CLI, user-gated).

Authorization flow:
  1. create_authorization_token(prompt) → UUID stored in _pending
  2. Server /lifeline/authorize?t=<token>&action=authorize|deny writes _pending
  3. wait_for_authorization(token) polls until resolved or expired
  4. If authorized: invoke_narrator(prompt) → claude -p <prompt>
  5. If denied/expired: return None
"""
from __future__ import annotations
import asyncio
import logging
import time
import uuid

_log = logging.getLogger(__name__)
_TIMEOUT = 300.0

# {token: {prompt, expires_at, authorized: None|True|False}}
_pending: dict[str, dict] = {}


def create_authorization_token(prompt: str, expires_in: int = 600) -> str:
    token = str(uuid.uuid4())
    _pending[token] = {
        "prompt": prompt,
        "expires_at": time.time() + expires_in,
        "authorized": None,
    }
    return token


def authorize_token(token: str, authorized: bool) -> bool:
    if token not in _pending:
        return False
    _pending[token]["authorized"] = authorized
    return True


def is_token_expired(token: str) -> bool:
    entry = _pending.get(token)
    return entry is None or time.time() > entry["expires_at"]


def get_pending_token_info(token: str) -> dict | None:
    return _pending.get(token)


async def wait_for_authorization(token: str, poll_interval: float = 2.0) -> bool | None:
    """Poll until authorized (True), denied (False), or expired (None)."""
    while True:
        entry = _pending.get(token)
        if entry is None:
            return None
        if time.time() > entry["expires_at"]:
            _log.warning("Narrator token %s expired — auto-DENY", token[:8])
            return None
        if entry["authorized"] is True:
            return True
        if entry["authorized"] is False:
            return False
        await asyncio.sleep(poll_interval)


async def invoke_narrator(prompt: str) -> str | None:
    """Run `claude -p <prompt>`. Returns stdout or None if unavailable/failed."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "claude", "-p", prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=_TIMEOUT)
        if proc.returncode == 0:
            return stdout.decode().strip()
        return None
    except FileNotFoundError:
        _log.warning("Narrator: 'claude' CLI not found")
        return None
    except asyncio.TimeoutError:
        _log.warning("Narrator timed out after %ss", _TIMEOUT)
        proc.kill()
        await proc.wait()
        return None
    except Exception as e:
        _log.warning("Narrator invocation failed: %s", e)
        return None

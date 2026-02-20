"""LogStreamer — intercepts agent events and forwards them to Node C."""
from __future__ import annotations
import logging
from typing import Callable, Awaitable

from jaraxxus.watchdog.watchdog_client import send_event as _default_send

_log = logging.getLogger(__name__)


class LogStreamer:
    """Call on_* methods at agent lifecycle points to forward events to the Pi."""

    def __init__(
        self,
        pi_url: str,
        send_fn: Callable[..., Awaitable[None]] | None = None,
        enabled: bool = True,
    ) -> None:
        self._pi_url = pi_url
        self._send = send_fn or _default_send
        self._enabled = enabled

    async def _emit(self, event_type: str, data: dict) -> None:
        if not self._enabled:
            return
        try:
            await self._send(event_type, data, pi_url=self._pi_url)
        except Exception as e:
            _log.debug("LogStreamer emit failed: %s", e)

    async def on_plan_created(self, task_id: str, steps: int) -> None:
        await self._emit("PLAN_CREATED", {"task_id": task_id, "steps": steps})

    async def on_tool_call(self, tool: str, task_id: str = "") -> None:
        await self._emit("TOOL_CALL", {"tool": tool, "task_id": task_id})

    async def on_tool_result(self, tool: str, success: bool, error: str = "") -> None:
        await self._emit("TOOL_RESULT", {"tool": tool, "success": success, "error": error})

    async def on_retry(self, failure_counter: int, task_id: str = "") -> None:
        await self._emit("RETRY", {"failure_counter": failure_counter, "task_id": task_id})

    async def on_plan_complete(self, steps_taken: int, task_id: str = "") -> None:
        await self._emit("PLAN_COMPLETE", {"steps_taken": steps_taken, "task_id": task_id})

"""HTTP client for Node C (Pi 500+ RWKV watchdog).

Two responsibilities:
1. send_event() — forward agent events to the Pi for RWKV processing
2. Alert buffer — /watchdog/alert endpoint POSTs alerts here; reflect_node reads them
"""
from __future__ import annotations
import logging
import time
import httpx

_log = logging.getLogger(__name__)

# Module-level alert buffer. Written by server /watchdog/alert, read by reflect_node.
_alerts: list[dict] = []


def add_alert(alert: dict) -> None:
    """Called by server /watchdog/alert endpoint."""
    _alerts.append(alert)


def get_and_clear_alerts() -> list[dict]:
    """Called by reflect_node at the start of each reflection."""
    alerts = list(_alerts)
    _alerts.clear()
    return alerts


async def send_event(event_type: str, data: dict, pi_url: str) -> None:
    """POST an agent event to the Pi ingestion endpoint. Drops silently on failure."""
    payload = {"event": event_type, "ts": time.time(), "data": data}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            await client.post(f"{pi_url}/ingest", json=payload)
    except Exception as e:
        _log.debug("Watchdog send_event failed (Pi may be offline): %s", e)


async def check_pi_health(pi_url: str) -> bool:
    """Ping Pi health endpoint. Returns True if reachable."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{pi_url}/health")
            return r.status_code == 200
    except Exception:
        return False

#!/usr/bin/env python3
"""
Jaraxxus Node C — Pi 500+ RWKV watchdog server.

Deployed to 192.168.1.27. Run with:
    uvicorn jaraxxus.watchdog.pi_server:app --host 0.0.0.0 --port 8082

Or standalone:
    python pi_server.py

Dependencies (install on Pi):
    pip install fastapi uvicorn httpx

RWKV.cpp binary must be built and accessible at RWKV_BIN_PATH.
Model at RWKV_MODEL_PATH (RWKV-v7-World-1.5B Q4_0, ~900MB).
"""
from __future__ import annotations
import asyncio
import logging
import os
import time
from collections import deque

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger("pi_watchdog")

NODE_A_URL = os.environ.get("NODE_A_URL", "http://nexus:8888")
RWKV_BIN_PATH = os.environ.get("RWKV_BIN_PATH", "./build/bin/rwkv-main")
RWKV_MODEL_PATH = os.environ.get("RWKV_MODEL_PATH", "./models/rwkv-v7-world-1.5b-q4_0.bin")

# Sliding window of recent events for pattern detection
_event_window: deque = deque(maxlen=20)

app = FastAPI(title="Jaraxxus Node C — Watchdog")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    return {"status": "ok", "node": "node_c_watchdog"}


@app.post("/ingest")
async def ingest(event: dict):
    """Receive agent event from Node A, update window, check for distress patterns."""
    _event_window.append(event)
    _log.debug("Event ingested: %s", event.get("event"))
    alert = _detect_patterns()
    if alert:
        _log.warning("Distress detected: %s (conf %.2f)", alert["alert"], alert["confidence"])
        asyncio.create_task(_send_alert(alert))
    return {"status": "ingested"}


def _detect_patterns() -> dict | None:
    """Analyse the event window for LOOP, THRASH, STALL, CASCADE patterns."""
    events = list(_event_window)
    if len(events) < 3:
        return None

    # LOOP: same error string in 3+ consecutive TOOL_RESULT failures
    failures = [e for e in events[-6:] if e.get("event") == "TOOL_RESULT" and not e.get("success")]
    if len(failures) >= 3:
        errors = [f.get("error", "") for f in failures[-3:]]
        if len(set(errors)) == 1 and errors[0]:
            return {
                "alert": "LOOP",
                "confidence": 0.92,
                "context": f"Identical error in 3 consecutive failures: {errors[0][:100]}",
                "recommendation": "ESCALATE_TO_REASONER",
            }

    # THRASH: PLAN_CREATED → RETRY → PLAN_CREATED with no PLAN_COMPLETE
    recent_types = [e.get("event") for e in events[-8:]]
    if ("PLAN_CREATED" in recent_types and "RETRY" in recent_types
            and "PLAN_COMPLETE" not in recent_types):
        retry_count = recent_types.count("RETRY")
        if retry_count >= 2:
            return {
                "alert": "THRASH",
                "confidence": 0.85,
                "context": f"Plan/retry cycle detected ({retry_count} retries, no completion)",
                "recommendation": "ESCALATE_TO_REASONER",
            }

    # STALL: same task_id active for > 5 minutes with no TOOL_RESULT
    now = time.time()
    plan_events = [e for e in events if e.get("event") == "PLAN_CREATED"]
    if plan_events:
        latest_plan = plan_events[-1]
        task_id = latest_plan.get("task_id")
        plan_ts = latest_plan.get("ts", now)
        results_for_task = [
            e for e in events
            if e.get("event") == "TOOL_RESULT" and e.get("ts", 0) > plan_ts
        ]
        if not results_for_task and (now - plan_ts) > 300:
            return {
                "alert": "STALL",
                "confidence": 0.80,
                "context": f"Task {task_id} active for {int(now - plan_ts)}s with no tool results",
                "recommendation": "ESCALATE_TO_REASONER",
            }

    return None


async def _send_alert(alert: dict) -> None:
    """POST alert back to Node A /watchdog/alert."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(f"{NODE_A_URL}/watchdog/alert", json=alert)
            _log.info("Alert sent to Node A: %s", alert["alert"])
    except Exception as e:
        _log.warning("Failed to send alert to Node A: %s", e)



# ── Phase 4: Recovery Protocol ────────────────────────────────────────────

_last_heartbeat_ts: list[float] = [0.0]  # mutable container for module-level update
_last_good_manifest: dict = {}
_crash_log: deque = deque(maxlen=5)


@app.post("/heartbeat")
async def heartbeat(data: dict):
    _last_heartbeat_ts[0] = time.time()
    return {"status": "ok"}


@app.post("/snapshot")
async def snapshot(data: dict):
    global _last_good_manifest
    _last_good_manifest = data.get("manifest", {})
    _log.info("Manifest snapshot received: %d tools", len(_last_good_manifest))
    return {"status": "snapshot_stored"}


@app.get("/recovery")
async def recovery():
    if not _crash_log:
        return {"has_crash": False, "crash_context": None, "last_good_manifest": _last_good_manifest}
    latest = _crash_log[-1]
    return {
        "has_crash": True,
        "crash_context": latest,
        "last_good_manifest": _last_good_manifest,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8082)

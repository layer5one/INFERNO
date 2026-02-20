"""Tests for Pi crash recovery protocol."""
import pytest
import time
from fastapi.testclient import TestClient


def test_heartbeat_updates_timestamp():
    from jaraxxus.watchdog.pi_server import app
    from jaraxxus.watchdog import pi_server
    pi_server._last_heartbeat_ts[0] = 0.0
    with TestClient(app) as client:
        resp = client.post("/heartbeat", json={"tool_count": 5})
        assert resp.status_code == 200
    assert pi_server._last_heartbeat_ts[0] > 0


def test_snapshot_stores_manifest():
    from jaraxxus.watchdog.pi_server import app
    from jaraxxus.watchdog import pi_server
    with TestClient(app) as client:
        resp = client.post("/snapshot", json={
            "manifest": {"filesystem": {"type": "builtin"}}
        })
        assert resp.status_code == 200
    assert "filesystem" in pi_server._last_good_manifest


def test_recovery_returns_empty_when_no_crash():
    from jaraxxus.watchdog.pi_server import app
    from jaraxxus.watchdog import pi_server
    pi_server._crash_log.clear()
    with TestClient(app) as client:
        resp = client.get("/recovery")
        data = resp.json()
        assert data["has_crash"] is False


def test_recovery_returns_crash_context():
    from jaraxxus.watchdog.pi_server import app
    from jaraxxus.watchdog import pi_server
    pi_server._crash_log.clear()
    pi_server._crash_log.append({
        "timestamp": time.time(),
        "failed_tool": "bad_tool",
        "error": "SegFault",
        "recommendation": "Exclude bad_tool",
    })
    pi_server._last_good_manifest = {"filesystem": {"type": "builtin"}}
    with TestClient(app) as client:
        resp = client.get("/recovery")
        data = resp.json()
        assert data["has_crash"] is True
        assert data["crash_context"]["failed_tool"] == "bad_tool"
        assert "filesystem" in data["last_good_manifest"]

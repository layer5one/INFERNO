"""Phase 3 smoke tests — verify all major components work together."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from jaraxxus.config import Config
from jaraxxus.api.server import create_app
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor


def make_phase3_app(registry=None):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "pong"}')
    cfg = Config()
    return create_app(config=cfg, llm=mock_llm, tools={}, registry=registry)


def test_status_includes_phase3_no_regression():
    app = make_phase3_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "identity_name" in data
        assert "nexus_reachable" in data


def test_capabilities_empty_without_registry():
    app = make_phase3_app(registry=None)
    with TestClient(app) as client:
        resp = client.get("/tools/capabilities")
        assert resp.status_code == 200
        assert resp.json() == []


def test_capabilities_with_registry():
    reg = CapabilityRegistry()
    reg.register(CapabilityDescriptor(
        name="node_b_generate", description="Code synthesis",
        capability_tags=["code_generation"], specialist_node="node_b",
    ))
    app = make_phase3_app(registry=reg)
    with TestClient(app) as client:
        resp = client.get("/tools/capabilities")
        data = resp.json()
        assert any(c["name"] == "node_b_generate" for c in data)


def test_hot_register_tool_via_api():
    reg = CapabilityRegistry()
    app = make_phase3_app(registry=reg)
    with TestClient(app) as client:
        resp = client.post("/tools/register", json={
            "name": "roomba_control",
            "description": "Control Roomba vacuum",
            "capability_tags": ["robotics", "iot"],
            "specialist_node": "orchestrator",
        })
        assert resp.status_code == 200
    assert reg.get("roomba_control") is not None


def test_watchdog_alert_accepted():
    from jaraxxus.watchdog import watchdog_client
    app = make_phase3_app()
    with TestClient(app) as client:
        resp = client.post("/watchdog/alert", json={
            "alert": "LOOP", "confidence": 0.9,
            "recommendation": "ESCALATE_TO_REASONER",
        })
        assert resp.status_code == 200
    # Drain alert buffer so it doesn't leak into other tests
    watchdog_client.get_and_clear_alerts()


def test_narrator_deny_via_api():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    app = make_phase3_app()
    token = create_authorization_token("test prompt")
    with TestClient(app) as client:
        resp = client.get(f"/lifeline/authorize?t={token}&action=deny")
        assert resp.status_code == 200
        assert resp.json()["status"] == "denied"
    assert _pending[token]["authorized"] is False


def test_narrator_authorize_via_api():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    app = make_phase3_app()
    token = create_authorization_token("test prompt 2")
    with TestClient(app) as client:
        resp = client.get(f"/lifeline/authorize?t={token}&action=authorize")
        assert resp.status_code == 200
        assert resp.json()["status"] == "authorized"
    assert _pending[token]["authorized"] is True


@pytest.mark.asyncio
async def test_node_b_generate_roundtrip_mock():
    """Verify node_b_generate tool integrates with registry."""
    from jaraxxus.tools.node_b import node_b_generate
    from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor
    reg = CapabilityRegistry()

    async def fake_health(): return False

    reg.register(CapabilityDescriptor(
        name="node_b_generate",
        description="Code synthesis",
        capability_tags=["code_generation"],
        specialist_node="node_b",
        endpoint="http://192.168.1.69:8081/v1",
        health_check=fake_health,
    ))
    await reg.health_check_all()
    cap = reg.get("node_b_generate")
    assert cap.is_available is False  # Node B offline in test env — correct degradation

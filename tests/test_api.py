import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from jaraxxus.config import Config
from jaraxxus.api.server import create_app


def make_test_app():
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(
        return_value=AIMessage(content='{"type": "direct", "content": "pong"}')
    )
    cfg = Config()
    return create_app(config=cfg, llm=mock_llm, tools={})


def test_status_endpoint():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "identity_name" in data
        assert "port" in data
        assert "nexus_url" in data
        assert "uptime_seconds" in data


def test_history_endpoint_empty():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.get("/history")
        assert resp.status_code == 200
        assert resp.json() == []


def test_history_endpoint_after_chat():
    app = make_test_app()
    with TestClient(app) as client:
        # Send a message
        client.post("/chat", json={"message": "hello"})
        # History should have the user message
        resp = client.get("/history")
        assert resp.status_code == 200
        history = resp.json()
        assert len(history) >= 1
        assert any(h["role"] == "user" for h in history)


def test_chat_endpoint_returns_200():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.post("/chat", json={"message": "ping"})
        assert resp.status_code == 200


def test_chat_endpoint_streams_events():
    """Response should be SSE format with at least one data: line."""
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.post("/chat", json={"message": "ping"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        lines = resp.text.split("\n")
        data_lines = [l for l in lines if l.startswith("data:")]
        assert len(data_lines) >= 1


def test_status_nexus_field_present():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "nexus_reachable" in data


def test_status_includes_node_health():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "node_b_reachable" in data
        assert "node_c_reachable" in data
        assert "forge_stats" in data
        assert "context_loaded" in data


def make_app_with_history(tmp_path):
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    import asyncio
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app
    from jaraxxus.memory.history_store import HistoryStore

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(
        return_value=AIMessage(content='{"type": "direct", "content": "pong"}')
    )
    cfg = Config()
    store = HistoryStore(str(tmp_path / "history.db"))
    asyncio.run(store.init())
    return create_app(config=cfg, llm=mock_llm, tools={}, history_store=store), store


def test_history_endpoint_uses_store(tmp_path):
    from fastapi.testclient import TestClient
    app, store = make_app_with_history(tmp_path)
    with TestClient(app) as client:
        resp = client.get("/history")
        assert resp.status_code == 200
        assert resp.json() == []


def test_chat_appends_to_store(tmp_path):
    from fastapi.testclient import TestClient
    app, store = make_app_with_history(tmp_path)
    with TestClient(app) as client:
        client.post("/chat", json={"message": "hello from store test"})
        history = client.get("/history").json()
        assert any(h["role"] == "user" and "hello from store test" in h["content"] for h in history)


def test_create_app_without_history_store_still_works():
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from fastapi.testclient import TestClient
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content='{"type": "direct", "content": "ok"}'))
    app = create_app(config=Config(), llm=mock_llm, tools={})
    with TestClient(app) as client:
        resp = client.get("/history")
        assert resp.status_code == 200


def test_watchdog_alert_endpoint():
    from jaraxxus.watchdog import watchdog_client
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.post("/watchdog/alert", json={
            "alert": "LOOP", "confidence": 0.9, "recommendation": "ESCALATE_TO_REASONER"
        })
        assert resp.status_code == 200
        assert resp.json()["status"] == "received"
    # Drain alert buffer so it doesn't leak into other tests
    watchdog_client.get_and_clear_alerts()


def test_tools_capabilities_endpoint():
    from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    reg = CapabilityRegistry()
    reg.register(CapabilityDescriptor(
        name="test_tool", description="A test",
        capability_tags=["test"], specialist_node="orchestrator",
    ))
    app = create_app(config=Config(), llm=mock_llm, tools={}, registry=reg)
    with TestClient(app) as client:
        resp = client.get("/tools/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert any(c["name"] == "test_tool" for c in data)


def test_tools_register_endpoint():
    from jaraxxus.tools.registry import CapabilityRegistry
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    reg = CapabilityRegistry()
    app = create_app(config=Config(), llm=mock_llm, tools={}, registry=reg)
    with TestClient(app) as client:
        resp = client.post("/tools/register", json={
            "name": "dynamic_tool", "description": "Dynamically registered",
            "capability_tags": ["dynamic"], "specialist_node": "orchestrator",
        })
        assert resp.status_code == 200
        assert reg.get("dynamic_tool") is not None


def test_lifeline_authorize_endpoint_deny():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    from jaraxxus.api.server import create_app
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    app = create_app(config=Config(), llm=mock_llm, tools={})
    token = create_authorization_token("test prompt")
    with TestClient(app) as client:
        resp = client.get(f"/lifeline/authorize?t={token}&action=deny")
        assert resp.status_code == 200
    assert _pending[token]["authorized"] is False

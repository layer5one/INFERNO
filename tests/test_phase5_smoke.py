"""Phase 5 smoke tests — verify production readiness."""
import pytest
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage


def test_context_loads_from_example():
    """Verify context.example.json is valid and loadable."""
    from jaraxxus.context import load_context
    path = Path("context.example.json")
    if path.exists():
        ctx = load_context(str(path))
        assert "environment" in ctx
        assert ctx["environment"]["owner"] == "Taylor"


def test_context_block_formatting():
    from jaraxxus.context import format_context_block
    ctx = {
        "environment": {"owner": "Taylor", "location": "apartment", "rooms": ["living room"]},
        "entities": {"Riker": {"type": "cat", "notes": "hates robovac"}},
        "network": {"subnet": "192.168.1.0/24"},
    }
    block = format_context_block(ctx)
    assert "SITUATIONAL AWARENESS" in block
    assert "Taylor" in block
    assert "Riker" in block


def test_config_example_is_valid_json():
    path = Path("config.example.json")
    if path.exists():
        data = json.loads(path.read_text())
        assert "models" in data
        assert "orchestrator" in data["models"]
        assert "coder" in data["models"]


def test_status_endpoint_has_node_health():
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app
    from fastapi.testclient import TestClient

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    app = create_app(config=Config(), llm=mock_llm, tools={})
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "node_b_reachable" in data
        assert "node_c_reachable" in data
        assert "forge_stats" in data
        assert "context_loaded" in data


@pytest.mark.asyncio
async def test_voice_speak_returns_none_without_model():
    from jaraxxus.api.voice import text_to_speech
    with patch("jaraxxus.api.voice._tts_model", None):
        result = await text_to_speech("test")
    assert result is None


@pytest.mark.asyncio
async def test_voice_stt_not_implemented():
    from jaraxxus.api.voice import speech_to_text
    with pytest.raises(NotImplementedError):
        await speech_to_text(b"audio")


def test_systemd_service_files_exist():
    """Verify service files were created."""
    assert Path("services/jaraxxus.service").exists()
    assert Path("services/jaraxxus-coder.service").exists()
    assert Path("services/jaraxxus-watchdog.service").exists()


def test_deploy_script_exists():
    assert Path("scripts/deploy.sh").exists()


def test_identity_accepts_context_block():
    from jaraxxus.identity import build_system_prompt
    prompt = build_system_prompt("Jaraxxus", context_block="SITUATIONAL AWARENESS:\nRiker is a cat")
    assert "Riker is a cat" in prompt
    assert "Jaraxxus" in prompt


def test_identity_works_without_context_block():
    from jaraxxus.identity import build_system_prompt
    prompt = build_system_prompt("Jaraxxus")
    assert "Jaraxxus" in prompt
    assert "SITUATIONAL AWARENESS" not in prompt

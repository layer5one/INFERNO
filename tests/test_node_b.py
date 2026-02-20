import pytest
import httpx
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_node_b_generate_success():
    from jaraxxus.tools.node_b import node_b_generate
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "def hello(): return 'world'"}}]
    }
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        result = await node_b_generate("write a hello function", language="python")
    assert result["success"] is True
    assert "def hello" in result["result"]
    assert result["node"] == "node_b"
    mock_resp.raise_for_status.assert_called_once()


@pytest.mark.asyncio
async def test_node_b_generate_returns_false_on_http_error():
    from jaraxxus.tools.node_b import node_b_generate
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500", request=MagicMock(), response=MagicMock()
    )
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        result = await node_b_generate("write something")
    assert result["success"] is False
    assert "error" in result
    assert result["node"] == "node_b"


@pytest.mark.asyncio
async def test_node_b_generate_fallback_on_error():
    from jaraxxus.tools.node_b import node_b_generate
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        result = await node_b_generate("write something")
    assert result["success"] is False
    assert "error" in result
    assert result["node"] == "node_b"


@pytest.mark.asyncio
async def test_node_b_health_check_true_on_200():
    from jaraxxus.tools.node_b import node_b_health_check
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)
        assert await node_b_health_check("http://192.168.1.69:8081/v1") is True


@pytest.mark.asyncio
async def test_node_b_health_check_false_on_exception():
    from jaraxxus.tools.node_b import node_b_health_check
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=Exception("timeout")
        )
        assert await node_b_health_check("http://192.168.1.69:8081/v1") is False


@pytest.mark.asyncio
async def test_node_b_uses_config_endpoint():
    from jaraxxus.tools.node_b import node_b_generate
    from jaraxxus.config import Config, ModelProfile
    cfg = Config()
    cfg.models["coder"] = ModelProfile(url="http://test-node:9999/v1", model="test")
    captured = []

    async def fake_post(url, json, **kw):
        captured.append(url)
        r = MagicMock()
        r.raise_for_status = MagicMock()
        r.json.return_value = {"choices": [{"message": {"content": "x"}}]}
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await node_b_generate("test", config=cfg)
    assert "test-node:9999" in captured[0]


@pytest.mark.asyncio
async def test_node_b_includes_language_in_prompt():
    from jaraxxus.tools.node_b import node_b_generate
    captured = []

    async def fake_post(url, json, **kw):
        captured.append(json)
        r = MagicMock()
        r.raise_for_status = MagicMock()
        r.json.return_value = {"choices": [{"message": {"content": "#!/bin/bash"}}]}
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await node_b_generate("list files", language="bash")
    assert "bash" in captured[0]["messages"][1]["content"].lower()

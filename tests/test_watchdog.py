import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock


def test_add_and_get_alerts():
    from jaraxxus.watchdog import watchdog_client
    watchdog_client._alerts.clear()
    watchdog_client.add_alert({"alert": "LOOP", "confidence": 0.9})
    alerts = watchdog_client.get_and_clear_alerts()
    assert len(alerts) == 1 and alerts[0]["alert"] == "LOOP"
    assert watchdog_client.get_and_clear_alerts() == []


def test_add_multiple_alerts():
    from jaraxxus.watchdog import watchdog_client
    watchdog_client._alerts.clear()
    watchdog_client.add_alert({"alert": "LOOP"})
    watchdog_client.add_alert({"alert": "STALL"})
    assert len(watchdog_client.get_and_clear_alerts()) == 2


@pytest.mark.asyncio
async def test_send_event_posts_to_ingest():
    from jaraxxus.watchdog import watchdog_client
    captured = []

    async def fake_post(url, json):
        captured.append({"url": url, "json": json})
        r = MagicMock()
        r.status_code = 200
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await watchdog_client.send_event(
            event_type="TOOL_RESULT",
            data={"tool": "read_file", "success": True},
            pi_url="http://192.168.1.27:8082",
        )
    assert len(captured) == 1 and "ingest" in captured[0]["url"]
    assert captured[0]["json"]["event"] == "TOOL_RESULT"
    assert "data" in captured[0]["json"]
    assert captured[0]["json"]["data"]["tool"] == "read_file"


@pytest.mark.asyncio
async def test_send_event_silent_on_connection_error():
    from jaraxxus.watchdog import watchdog_client
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        await watchdog_client.send_event(
            event_type="PLAN_CREATED", data={"steps": 3},
            pi_url="http://192.168.1.27:8082",
        )  # must not raise


@pytest.mark.asyncio
async def test_pi_health_check_true():
    from jaraxxus.watchdog import watchdog_client
    mock_r = MagicMock()
    mock_r.status_code = 200
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_r)
        assert await watchdog_client.check_pi_health("http://192.168.1.27:8082") is True


@pytest.mark.asyncio
async def test_pi_health_check_false():
    from jaraxxus.watchdog import watchdog_client
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=Exception("timeout")
        )
        assert await watchdog_client.check_pi_health("http://192.168.1.27:8082") is False


def test_log_streamer_emits_plan_created():
    from jaraxxus.watchdog.log_streamer import LogStreamer
    events = []

    async def fake_send(event_type, data, pi_url):
        events.append({"type": event_type, "data": data})

    streamer = LogStreamer(pi_url="http://test", send_fn=fake_send)
    asyncio.run(streamer.on_plan_created(task_id="abc", steps=3))
    assert events[0]["type"] == "PLAN_CREATED"
    assert events[0]["data"]["task_id"] == "abc"


def test_log_streamer_emits_tool_result():
    from jaraxxus.watchdog.log_streamer import LogStreamer
    events = []

    async def fake_send(event_type, data, pi_url):
        events.append({"type": event_type, "data": data})

    streamer = LogStreamer(pi_url="http://test", send_fn=fake_send)
    asyncio.run(streamer.on_tool_result(tool="read_file", success=False, error="Permission denied"))
    assert events[0]["type"] == "TOOL_RESULT"
    assert events[0]["data"]["success"] is False

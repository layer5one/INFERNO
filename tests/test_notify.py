import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.mark.asyncio
async def test_notify_sends_post_to_correct_url():
    from jaraxxus.notify import notify
    captured = {}

    async def fake_post(url, **kwargs):
        captured["url"] = url
        r = MagicMock()
        r.status_code = 200
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        result = await notify("T", "B", severity="warning",
                              ntfy_url="https://ntfy.sh", ntfy_topic="test-topic")

    assert "test-topic" in captured["url"]
    assert result is True


@pytest.mark.asyncio
async def test_notify_critical_sets_priority_5():
    from jaraxxus.notify import notify
    captured = {}

    async def fake_post(url, **kwargs):
        captured["headers"] = kwargs["headers"]
        r = MagicMock()
        r.status_code = 200
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await notify("T", "B", severity="critical",
                     ntfy_url="https://ntfy.sh", ntfy_topic="x")

    assert captured["headers"]["Priority"] == "5"


@pytest.mark.asyncio
async def test_notify_info_sets_priority_2():
    from jaraxxus.notify import notify
    captured = {}

    async def fake_post(url, **kwargs):
        captured["headers"] = kwargs["headers"]
        r = MagicMock()
        r.status_code = 200
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await notify("T", "B", severity="info",
                     ntfy_url="https://ntfy.sh", ntfy_topic="x")

    assert captured["headers"]["Priority"] == "2"


@pytest.mark.asyncio
async def test_notify_sets_click_header_when_url_provided():
    from jaraxxus.notify import notify
    captured = {}

    async def fake_post(url, **kwargs):
        captured["headers"] = kwargs["headers"]
        r = MagicMock()
        r.status_code = 200
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await notify("T", "B", severity="info", url="http://nexus/authorize",
                     ntfy_url="https://ntfy.sh", ntfy_topic="x")

    assert captured["headers"]["Click"] == "http://nexus/authorize"


@pytest.mark.asyncio
async def test_notify_returns_false_on_exception():
    from jaraxxus.notify import notify
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("connection refused")
        )
        result = await notify("T", "B", severity="warning",
                              ntfy_url="https://ntfy.sh", ntfy_topic="x")
    assert result is False

"""Tests for the read-only documentation fetcher."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_fetch_github_readme():
    from jaraxxus.tools.docs_fetcher import fetch_docs
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "# Valetudo\nREST API docs here..."
    mock_resp.raise_for_status = MagicMock()
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)
        result = await fetch_docs("https://raw.githubusercontent.com/Hypfer/Valetudo/master/README.md")
    assert result is not None
    assert "Valetudo" in result


@pytest.mark.asyncio
async def test_fetch_returns_none_on_error():
    from jaraxxus.tools.docs_fetcher import fetch_docs
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        result = await fetch_docs("http://unreachable.local/api")
    assert result is None


@pytest.mark.asyncio
async def test_fetch_truncates_large_content():
    from jaraxxus.tools.docs_fetcher import fetch_docs, MAX_CONTENT_SIZE
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "x" * (MAX_CONTENT_SIZE + 10000)
    mock_resp.raise_for_status = MagicMock()
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)
        result = await fetch_docs("http://example.com/big.md")
    assert result is not None
    assert len(result) <= MAX_CONTENT_SIZE + 100  # allow small overhead for truncation marker


@pytest.mark.asyncio
async def test_fetch_local_endpoint():
    from jaraxxus.tools.docs_fetcher import fetch_docs
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = '{"endpoints": ["/api/v2/robot/state"]}'
    mock_resp.raise_for_status = MagicMock()
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)
        result = await fetch_docs("http://192.168.1.50/api")
    assert result is not None
    assert "endpoints" in result

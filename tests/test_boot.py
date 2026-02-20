"""Smoke-tests for the boot sequence with memory stores."""
import pytest
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
from jaraxxus.config import Config
from jaraxxus.memory.codex import CodexStore
from jaraxxus.memory.history_store import HistoryStore
from jaraxxus.api.server import create_app


async def test_full_stack_with_stores(tmp_path):
    from fastapi.testclient import TestClient
    cfg = Config(codex_dir=str(tmp_path / "codex"), log_dir=str(tmp_path / "logs"))
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content='{"type": "direct", "content": "hello"}'))
    codex = CodexStore(path=cfg.codex_dir, model_name=cfg.embedding_model)
    history_store = HistoryStore(str(tmp_path / "history.db"))
    await history_store.init()
    app = create_app(config=cfg, llm=mock_llm, tools={}, history_store=history_store)
    with TestClient(app) as client:
        assert client.get("/history").json() == []
        client.post("/chat", json={"message": "test message"})
        history = client.get("/history").json()
        assert any(h["role"] == "user" for h in history)
    await history_store.close()
    codex.close()


async def test_codex_store_boots_without_error(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    results = await codex.query_similar("anything", top_k=3)
    assert results == []
    codex.close()


async def test_history_store_boots_without_error(tmp_path):
    hs = HistoryStore(str(tmp_path / "h.db"))
    await hs.init()
    await hs.append("user", "hi", session_id="test")
    rows = await hs.get()
    assert len(rows) == 1
    await hs.close()

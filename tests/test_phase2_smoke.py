"""Phase 2 integration smoke tests."""
import pytest
from jaraxxus.memory.codex import CodexStore
from jaraxxus.memory.history_store import HistoryStore
from jaraxxus.config import Config


async def test_codex_roundtrip(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    lesson_id = await codex.store_lesson(
        task_description="Convert CSV to JSON using Python",
        solution_summary="Read with csv.DictReader, write with json.dumps",
        tools_used=["run_code"],
        step_count=1,
    )
    assert len(lesson_id) == 36
    results = await codex.query_similar("transform CSV file to JSON format", top_k=3)
    assert len(results) >= 1
    assert "CSV" in results[0]["task_description"] or "JSON" in results[0]["task_description"]
    codex.close()


async def test_history_roundtrip(tmp_path):
    db_path = str(tmp_path / "history.db")
    hs = HistoryStore(db_path)
    await hs.init()
    await hs.append("user", "What time is it?", session_id="sess-1")
    await hs.append("assistant", "It is noon.", session_id="sess-1")
    await hs.close()

    hs2 = HistoryStore(db_path)
    await hs2.init()
    rows = await hs2.get(limit=10)
    await hs2.close()
    assert len(rows) == 2
    assert rows[1]["content"] == "It is noon."


def test_config_defaults_for_memory_lake():
    cfg = Config()
    assert "codex" in cfg.codex_dir
    assert cfg.codex_top_k == 3
    assert cfg.embedding_model == "all-MiniLM-L6-v2"

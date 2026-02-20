"""Tests for HistoryStore — persistent SQLite conversation log."""
import pytest
import time
from jaraxxus.memory.history_store import HistoryStore


@pytest.fixture
async def store(tmp_path):
    hs = HistoryStore(str(tmp_path / "history.db"))
    await hs.init()
    yield hs
    await hs.close()


async def test_init_creates_table(tmp_path):
    hs = HistoryStore(str(tmp_path / "h.db"))
    await hs.init()
    await hs.close()
    assert (tmp_path / "h.db").exists()


async def test_append_and_get(store):
    await store.append("user", "hello world", session_id="s1")
    rows = await store.get(limit=10)
    assert len(rows) == 1
    assert rows[0]["role"] == "user"
    assert rows[0]["content"] == "hello world"
    assert rows[0]["session_id"] == "s1"
    assert "timestamp" in rows[0]
    assert "id" in rows[0]


async def test_append_multiple_messages(store):
    await store.append("user", "msg1", session_id="s1")
    await store.append("assistant", "msg2", session_id="s1")
    await store.append("user", "msg3", session_id="s1")
    rows = await store.get(limit=10)
    assert len(rows) == 3
    assert rows[0]["content"] == "msg1"
    assert rows[1]["content"] == "msg2"
    assert rows[2]["content"] == "msg3"


async def test_get_limit(store):
    for i in range(5):
        await store.append("user", f"msg{i}", session_id="s1")
    rows = await store.get(limit=3)
    assert len(rows) == 3


async def test_get_offset(store):
    for i in range(5):
        await store.append("user", f"msg{i}", session_id="s1")
    rows = await store.get(limit=10, offset=2)
    assert len(rows) == 3
    assert rows[0]["content"] == "msg2"


async def test_get_empty_store(store):
    rows = await store.get()
    assert rows == []


async def test_persist_across_instances(tmp_path):
    db_path = str(tmp_path / "persist.db")
    hs1 = HistoryStore(db_path)
    await hs1.init()
    await hs1.append("user", "persistent message", session_id="s1")
    await hs1.close()

    hs2 = HistoryStore(db_path)
    await hs2.init()
    rows = await hs2.get()
    await hs2.close()

    assert len(rows) == 1
    assert rows[0]["content"] == "persistent message"


async def test_session_id_stored(store):
    await store.append("user", "hi", session_id="session-abc")
    rows = await store.get()
    assert rows[0]["session_id"] == "session-abc"


async def test_timestamp_is_float(store):
    t_before = time.time()
    await store.append("user", "hi", session_id="s1")
    t_after = time.time()
    rows = await store.get()
    ts = rows[0]["timestamp"]
    assert isinstance(ts, float)
    assert t_before <= ts <= t_after

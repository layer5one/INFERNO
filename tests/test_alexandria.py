"""Tests for Alexandria — the documentation cache."""
import pytest
from jaraxxus.memory.alexandria import AlexandriaStore


@pytest.mark.asyncio
async def test_store_and_query(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    await store.store_doc(
        source="github:Hypfer/Valetudo",
        version="2024.12.0",
        topic="REST API endpoints",
        content="GET /api/v2/robot/state returns current vacuum state...",
    )
    results = await store.query("valetudo robot state", top_k=3)
    assert len(results) >= 1
    assert "Valetudo" in results[0]["source"]


@pytest.mark.asyncio
async def test_query_empty_returns_empty(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    results = await store.query("anything", top_k=3)
    assert results == []


@pytest.mark.asyncio
async def test_store_updates_times_used(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    await store.store_doc(source="test", version="1", topic="t", content="c")
    results = await store.query("c", top_k=1)
    assert results[0]["times_used"] >= 1


@pytest.mark.asyncio
async def test_prune_removes_old_unused(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    await store.store_doc(source="old", version="1", topic="old", content="old content")
    # Prune with 0-day threshold (everything is "old")
    pruned = await store.prune(max_age_days=0, min_uses=5)
    assert pruned >= 1
    results = await store.query("old content", top_k=1)
    assert results == []


def test_close(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    store.close()
    assert store._table is None

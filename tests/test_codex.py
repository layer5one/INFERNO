"""Tests for CodexStore — LanceDB experiential memory."""
import pytest
from jaraxxus.memory.codex import CodexStore


@pytest.fixture
async def codex(tmp_path):
    store = CodexStore(path=str(tmp_path / "codex"))
    yield store
    store.close()


async def test_store_and_query_basic(codex):
    await codex.store_lesson(
        task_description="Write a Python script that lists files",
        solution_summary="Used list_directory tool, succeeded on first attempt",
        tools_used=["list_directory"],
        step_count=1,
    )
    results = await codex.query_similar("list files in a directory", top_k=3)
    assert len(results) == 1
    assert results[0]["task_description"] == "Write a Python script that lists files"


async def test_store_multiple_and_top_k(codex):
    descriptions = [
        "Read a file from disk", "Write output to a file",
        "Run a Python script", "List directory contents", "Create a new directory",
    ]
    for desc in descriptions:
        await codex.store_lesson(
            task_description=desc,
            solution_summary=f"Handled: {desc}",
            tools_used=["read_file"],
            step_count=1,
        )
    results = await codex.query_similar("file operations", top_k=3)
    assert len(results) <= 3


async def test_query_returns_dict_with_required_fields(codex):
    await codex.store_lesson(
        task_description="Execute a bash command",
        solution_summary="Used run_code with bash language",
        tools_used=["run_code"],
        step_count=2,
    )
    results = await codex.query_similar("run bash command", top_k=1)
    assert len(results) == 1
    row = results[0]
    for field in ("id", "task_description", "solution_summary", "tools_used", "step_count", "timestamp"):
        assert field in row


async def test_query_empty_store(codex):
    results = await codex.query_similar("anything", top_k=5)
    assert results == []


async def test_store_lesson_tools_used_list(codex):
    await codex.store_lesson(
        task_description="Multi-step task",
        solution_summary="Used several tools",
        tools_used=["read_file", "write_file", "run_code"],
        step_count=3,
    )
    results = await codex.query_similar("multi step", top_k=1)
    assert isinstance(results[0]["tools_used"], list)
    assert "run_code" in results[0]["tools_used"]


async def test_semantic_relevance(codex):
    await codex.store_lesson(
        task_description="Parse JSON from a REST API response",
        solution_summary="Fetched with httpx, parsed with json.loads",
        tools_used=["run_code"],
        step_count=2,
    )
    await codex.store_lesson(
        task_description="Sort a list of integers",
        solution_summary="Used sorted() built-in",
        tools_used=["run_code"],
        step_count=1,
    )
    results = await codex.query_similar("deserialise API payload", top_k=1)
    assert "JSON" in results[0]["task_description"] or "REST" in results[0]["task_description"]


async def test_close_is_idempotent(codex):
    codex.close()
    codex.close()


async def test_lesson_id_is_uuid_string(codex):
    await codex.store_lesson(
        task_description="anything",
        solution_summary="did it",
        tools_used=[],
        step_count=0,
    )
    results = await codex.query_similar("anything", top_k=1)
    import uuid
    uuid.UUID(results[0]["id"])

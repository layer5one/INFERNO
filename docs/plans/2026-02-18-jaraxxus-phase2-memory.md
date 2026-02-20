# Jaraxxus Phase 2 — Memory Lake Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Give Jaraxxus persistent experiential memory (LanceDB Codex) and persistent conversation history (SQLite), so lessons survive restarts and inform future planning.

**Architecture:** CodexStore wraps LanceDB + sentence-transformers for semantic lesson retrieval. HistoryStore wraps aiosqlite for durable conversation logs. Both are injected at boot and wired into NodeFactory and the FastAPI server.

**Tech Stack:** Python 3.13, lancedb>=0.8, sentence-transformers>=3.0, aiosqlite>=0.20, pytest, pytest-asyncio

---

## Tasks

1. Install Phase 2 dependencies
2. Extend Config for Memory Lake (codex_dir, codex_top_k, embedding_model)
3. HistoryStore — SQLite persistent conversation log
4. CodexStore — LanceDB vector lesson memory
5. Wire HistoryStore into the FastAPI server
6. Wire CodexStore into NodeFactory (plan_node queries, reflect_node stores)
7. Wire both stores into main.py boot
8. Build graph with Codex support
9. Phase 2 smoke tests and final verification

---

## Task 1: Install Phase 2 Dependencies

**Files:** `requirements.txt`

Add to requirements.txt:
```
lancedb>=0.8
sentence-transformers>=3.0
aiosqlite>=0.20
```

Install:
```bash
.venv/bin/pip install "lancedb>=0.8" "sentence-transformers>=3.0" "aiosqlite>=0.20"
```

Verify:
```bash
.venv/bin/python -c "import lancedb; import sentence_transformers; import aiosqlite; print('all ok')"
```

Run full suite: `.venv/bin/pytest tests/ -q` → 68 passed

Commit:
```bash
git add requirements.txt
git commit -m "chore: add Phase 2 deps — lancedb, sentence-transformers, aiosqlite"
```

---

## Task 2: Extend Config for Memory Lake

**Files:** `jaraxxus/config.py` (modify), `tests/test_config.py` (modify)

**Step 1: Write failing tests** — add to `tests/test_config.py`:

```python
def test_config_codex_dir_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.codex_dir == str(Path.home() / ".jaraxxus" / "codex")

def test_config_codex_top_k_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.codex_top_k == 3

def test_config_embedding_model_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.embedding_model == "all-MiniLM-L6-v2"

def test_config_codex_dir_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"codex_dir": "/custom/codex"}')
    cfg = load_config(cfg_file)
    assert cfg.codex_dir == "/custom/codex"
```

**Step 2: Run to verify failure:**
```bash
.venv/bin/pytest tests/test_config.py -v -k "codex or embedding"
```

**Step 3: Implement** — add to `Config` dataclass after `history_max_messages`:

```python
# Memory Lake — Phase 2
codex_dir: str = field(default_factory=lambda: str(Path.home() / ".jaraxxus" / "codex"))
codex_top_k: int = 3
embedding_model: str = "all-MiniLM-L6-v2"
```

(Path is already imported in config.py)

**Step 4:** `.venv/bin/pytest tests/test_config.py -v` → all pass

**Step 5:** `.venv/bin/pytest tests/ -q` → 68 passed (no regressions)

**Step 6: Commit:**
```bash
git add jaraxxus/config.py tests/test_config.py
git commit -m "feat(config): add codex_dir, codex_top_k, embedding_model for Phase 2"
```

---

## Task 3: HistoryStore — SQLite Persistent Conversation Log

**Files:** `jaraxxus/memory/history_store.py` (create), `tests/test_history_store.py` (create)

**Step 1: Write failing tests** — create `tests/test_history_store.py`:

```python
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
```

**Step 2: Run to verify failure:**
```bash
.venv/bin/pytest tests/test_history_store.py -v
```
Expected: `ModuleNotFoundError`

**Step 3: Implement** — create `jaraxxus/memory/history_store.py`:

```python
"""SQLite-backed persistent conversation history."""
from __future__ import annotations
import time
import aiosqlite


_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    role        TEXT    NOT NULL,
    content     TEXT    NOT NULL,
    timestamp   REAL    NOT NULL,
    session_id  TEXT    NOT NULL
)
"""
_INSERT = "INSERT INTO messages (role, content, timestamp, session_id) VALUES (?, ?, ?, ?)"
_SELECT = "SELECT id, role, content, timestamp, session_id FROM messages ORDER BY id ASC LIMIT ? OFFSET ?"


class HistoryStore:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self._db = await aiosqlite.connect(self._db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute(_CREATE_TABLE)
        await self._db.commit()

    async def append(self, role: str, content: str, session_id: str) -> None:
        assert self._db is not None, "Call init() before append()"
        await self._db.execute(_INSERT, (role, content, time.time(), session_id))
        await self._db.commit()

    async def get(self, limit: int = 50, offset: int = 0) -> list[dict]:
        assert self._db is not None, "Call init() before get()"
        async with self._db.execute(_SELECT, (limit, offset)) as cursor:
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None
```

**Step 4:** `.venv/bin/pytest tests/test_history_store.py -v` → 9 PASSED

**Step 5:** `.venv/bin/pytest tests/ -q` → all pass

**Step 6: Commit:**
```bash
git add jaraxxus/memory/history_store.py tests/test_history_store.py
git commit -m "feat(memory): HistoryStore — SQLite-backed persistent conversation log"
```

---

## Task 4: CodexStore — LanceDB Vector Lesson Memory

**Files:** `jaraxxus/memory/codex.py` (create), `tests/test_codex.py` (create)

**Step 1: Write failing tests** — create `tests/test_codex.py`:

```python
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
```

**Step 2: Run to verify failure:**
```bash
.venv/bin/pytest tests/test_codex.py -v
```
Expected: `ModuleNotFoundError`

**Step 3: Implement** — create `jaraxxus/memory/codex.py`:

```python
"""LanceDB-backed experiential memory (the Codex).

Each lesson encodes a completed task: what was asked, what worked,
which tools were used, and how many steps it took.

Schema:
    id               str        UUID v4
    task_description str        Original user request / task summary
    vector           float32[]  384-dim sentence embedding
    solution_summary str        What the agent did that worked
    tools_used       str        JSON-encoded list[str]
    step_count       int        Number of plan steps taken
    timestamp        float      epoch seconds

Storage: config.codex_dir  (default ~/.jaraxxus/codex/)
"""
from __future__ import annotations
import json
import time
import uuid
from pathlib import Path
from typing import Any

import lancedb
from sentence_transformers import SentenceTransformer

_EMBED_DIM = 384
_DEFAULT_MODEL = "all-MiniLM-L6-v2"
_model_cache: dict[str, SentenceTransformer] = {}


def _get_model(name: str) -> SentenceTransformer:
    if name not in _model_cache:
        _model_cache[name] = SentenceTransformer(name)
    return _model_cache[name]


def _embed(text: str, model_name: str) -> list[float]:
    return _get_model(model_name).encode(text, normalize_embeddings=True).tolist()


def _make_row(
    task_description: str,
    solution_summary: str,
    tools_used: list[str],
    step_count: int,
    embedding: list[float],
) -> dict[str, Any]:
    return {
        "id": str(uuid.uuid4()),
        "task_description": task_description,
        "vector": embedding,
        "solution_summary": solution_summary,
        "tools_used": json.dumps(tools_used),
        "step_count": step_count,
        "timestamp": time.time(),
    }


class CodexStore:
    TABLE_NAME = "lessons"

    def __init__(self, path: str, model_name: str = _DEFAULT_MODEL) -> None:
        self._path = path
        self._model_name = model_name
        Path(path).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(path)
        self._table: Any | None = None
        self._ensure_table()

    def _ensure_table(self) -> None:
        if self.TABLE_NAME in self._db.table_names():
            self._table = self._db.open_table(self.TABLE_NAME)
        else:
            seed = _make_row("__seed__", "__seed__", [], 0, [0.0] * _EMBED_DIM)
            self._table = self._db.create_table(self.TABLE_NAME, data=[seed])
            self._table.delete("task_description = '__seed__'")

    async def store_lesson(
        self,
        task_description: str,
        solution_summary: str,
        tools_used: list[str],
        step_count: int,
    ) -> str:
        embedding = _embed(task_description, self._model_name)
        row = _make_row(task_description, solution_summary, tools_used, step_count, embedding)
        self._table.add([row])
        return row["id"]

    async def query_similar(self, text: str, top_k: int = 3) -> list[dict]:
        try:
            count = self._table.count_rows()
        except Exception:
            return []
        if count == 0:
            return []
        query_vec = _embed(text, self._model_name)
        results = self._table.search(query_vec).limit(min(top_k, count)).to_list()
        output = []
        for row in results:
            tools = row.get("tools_used", "[]")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except (json.JSONDecodeError, ValueError):
                    tools = []
            output.append({
                "id": row["id"],
                "task_description": row["task_description"],
                "solution_summary": row["solution_summary"],
                "tools_used": tools,
                "step_count": row["step_count"],
                "timestamp": row["timestamp"],
            })
        return output

    def close(self) -> None:
        self._table = None
        self._db = None
```

**Note:** First run downloads `all-MiniLM-L6-v2` (~22MB) to `~/.cache/huggingface/`.

**Step 4:** `.venv/bin/pytest tests/test_codex.py -v` → 8 PASSED

**Step 5:** `.venv/bin/pytest tests/ -q` → all pass

**Step 6: Commit:**
```bash
git add jaraxxus/memory/codex.py tests/test_codex.py
git commit -m "feat(memory): CodexStore — LanceDB semantic lesson memory"
```

---

## Task 5: Wire HistoryStore into the FastAPI Server

**Files:** `jaraxxus/api/server.py` (modify), `tests/test_api.py` (modify)

**Step 1: Write failing tests** — add to `tests/test_api.py`:

```python
def make_app_with_history(tmp_path):
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    import asyncio
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app
    from jaraxxus.memory.history_store import HistoryStore

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(
        return_value=AIMessage(content='{"type": "direct", "content": "pong"}')
    )
    cfg = Config()
    store = HistoryStore(str(tmp_path / "history.db"))
    asyncio.get_event_loop().run_until_complete(store.init())
    return create_app(config=cfg, llm=mock_llm, tools={}, history_store=store), store


def test_history_endpoint_uses_store(tmp_path):
    from fastapi.testclient import TestClient
    app, store = make_app_with_history(tmp_path)
    with TestClient(app) as client:
        resp = client.get("/history")
        assert resp.status_code == 200
        assert resp.json() == []


def test_chat_appends_to_store(tmp_path):
    from fastapi.testclient import TestClient
    app, store = make_app_with_history(tmp_path)
    with TestClient(app) as client:
        client.post("/chat", json={"message": "hello from store test"})
        history = client.get("/history").json()
        assert any(h["role"] == "user" and "hello from store test" in h["content"] for h in history)


def test_create_app_without_history_store_still_works():
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from fastapi.testclient import TestClient
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content='{"type": "direct", "content": "ok"}'))
    app = create_app(config=Config(), llm=mock_llm, tools={})
    with TestClient(app) as client:
        resp = client.get("/history")
        assert resp.status_code == 200
```

**Step 2: Run to verify failure:**
```bash
.venv/bin/pytest tests/test_api.py -v -k "store"
```

**Step 3: Modify `jaraxxus/api/server.py`** — update `create_app` signature:

```python
from jaraxxus.memory.history_store import HistoryStore

def create_app(
    config: Config,
    llm,
    tools: dict,
    history_store: HistoryStore | None = None,
) -> FastAPI:
```

Then in `/history`:
```python
@app.get("/history")
async def history(limit: int = 50, offset: int = 0):
    if history_store is not None:
        return await history_store.get(limit=limit, offset=offset)
    return _history[offset: offset + limit]
```

In `/chat`, replace `_history.append(user_entry)` with:
```python
if history_store is not None:
    await history_store.append("user", req.message, session_id=req.task_id or "default")
else:
    _history.append({"role": "user", "content": req.message, "timestamp": time.time()})
```

And the assistant append inside the generator:
```python
if history_store is not None:
    await history_store.append("assistant", answer, session_id=req.task_id or "default")
else:
    _history.append({"role": "assistant", "content": answer, "timestamp": time.time()})
```

**Step 4:** `.venv/bin/pytest tests/test_api.py -v` → all pass

**Step 5:** `.venv/bin/pytest tests/ -q` → all pass

**Step 6: Commit:**
```bash
git add jaraxxus/api/server.py tests/test_api.py
git commit -m "feat(api): wire HistoryStore into /chat and /history with in-memory fallback"
```

---

## Task 6: Wire CodexStore into NodeFactory

**Files:** `jaraxxus/agent/nodes.py` (modify), `tests/test_nodes.py` (modify)

**Step 1: Write failing tests** — add to `tests/test_nodes.py`:

```python
from jaraxxus.memory.codex import CodexStore


def make_factory_with_codex(llm_response, codex, tools=None):
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=llm_response))
    return NodeFactory(llm=mock_llm, tools=tools or {}, config=CFG, codex=codex)


async def test_plan_node_queries_codex_when_provided(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    await codex.store_lesson(
        task_description="List files in /tmp",
        solution_summary="Used list_directory tool",
        tools_used=["list_directory"],
        step_count=1,
    )
    original_query = codex.query_similar
    call_log = []
    async def tracked_query(text, top_k=3):
        call_log.append(text)
        return await original_query(text, top_k=top_k)
    codex.query_similar = tracked_query

    factory = make_factory_with_codex('{"type": "direct", "content": "done"}', codex=codex)
    state = make_initial_state("show me what is in /tmp")
    factory.plan_node(state)
    assert len(call_log) == 1
    codex.close()


async def test_plan_node_injects_lessons_into_context(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    await codex.store_lesson(
        task_description="Create a directory tree",
        solution_summary="Used create_directory then write_file in two steps",
        tools_used=["create_directory", "write_file"],
        step_count=2,
    )
    captured = []
    def capture_invoke(messages):
        captured.extend(messages)
        return AIMessage(content='{"type": "direct", "content": "ok"}')

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(side_effect=capture_invoke)
    factory = NodeFactory(llm=mock_llm, tools={}, config=CFG, codex=codex)
    factory.plan_node(make_initial_state("make a directory structure"))
    all_content = " ".join(m.content for m in captured if hasattr(m, "content"))
    assert "Past experience" in all_content or "Create a directory" in all_content
    codex.close()


async def test_plan_node_no_codex_unchanged_behaviour():
    factory = make_factory('{"type": "direct", "content": "fine"}')
    updates = factory.plan_node(make_initial_state("do something"))
    assert updates["current_plan"][0]["type"] == "direct"


async def test_reflect_node_stores_lesson_on_success(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    factory = make_factory_with_codex('{"type": "direct", "content": "x"}', codex=codex)
    state = make_initial_state("run a task")
    state["current_plan"] = [{"step": 1, "tool": "some_tool"}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": True, "tool": "some_tool", "result": "ok", "error": ""}]
    state["failure_counter"] = 0
    route, _ = factory.reflect_node(state)
    assert route == "end"
    results = await codex.query_similar("run a task", top_k=1)
    assert len(results) == 1
    codex.close()


async def test_reflect_node_no_store_on_failure(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    factory = make_factory_with_codex('{"type": "direct", "content": "x"}', codex=codex)
    state = make_initial_state("do a thing")
    state["current_plan"] = [{"step": 1, "tool": "bad_tool"}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": False, "tool": "bad_tool", "result": {}, "error": "fail"}]
    state["failure_counter"] = 0
    factory.reflect_node(state)
    results = await codex.query_similar("do a thing", top_k=1)
    assert len(results) == 0
    codex.close()
```

**Step 2: Run to verify failure:**
```bash
.venv/bin/pytest tests/test_nodes.py -v -k "codex"
```

**Step 3: Modify `jaraxxus/agent/nodes.py`**

Add `codex=None` to `NodeFactory.__init__`. In `plan_node`, before building context:

```python
codex_context = ""
if self._codex is not None:
    try:
        lessons = _run_async(self._codex.query_similar(
            _extract_user_message(state), top_k=self._config.codex_top_k
        ))
        if lessons:
            parts = [
                f"- Task: {l['task_description']}\n"
                f"  Solution: {l['solution_summary']}\n"
                f"  Tools: {', '.join(l['tools_used'])}"
                for l in lessons
            ]
            codex_context = "Past experience:\n" + "\n".join(parts)
    except Exception:
        pass
```

In `reflect_node`, after `self._working_memory.force_chapter()` on plan completion:

```python
if self._codex is not None:
    try:
        tools_used = list({s.get("tool","") for s in history if s.get("tool")})
        _run_async(self._codex.store_lesson(
            task_description=_extract_user_message(state),
            solution_summary=f"Completed {len(history)} step(s) using: {', '.join(tools_used) or 'no tools'}.",
            tools_used=tools_used,
            step_count=len(history),
        ))
    except Exception:
        pass
```

Add helpers at bottom of file:

```python
def _extract_user_message(state: AgentState) -> str:
    for msg in state.get("messages", []):
        if hasattr(msg, "content") and msg.__class__.__name__ == "HumanMessage":
            return msg.content
    return "unknown task"

def _run_async(coro):
    """Run async coroutine from synchronous context (plan_node / reflect_node)."""
    import asyncio
    try:
        loop = asyncio.get_event_loop()
        if not loop.is_running():
            return loop.run_until_complete(coro)
    except RuntimeError:
        pass
    return asyncio.run(coro)
```

**Step 4:** `.venv/bin/pytest tests/test_nodes.py -v` → all pass

**Step 5:** `.venv/bin/pytest tests/ -q` → all pass

**Step 6: Commit:**
```bash
git add jaraxxus/agent/nodes.py tests/test_nodes.py
git commit -m "feat(nodes): inject CodexStore — plan_node queries, reflect_node stores on success"
```

---

## Task 7: Wire Both Stores into main.py Boot

**Files:** `main.py` (modify), `tests/test_boot.py` (create)

**Step 1: Write tests** — create `tests/test_boot.py`:

```python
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
```

**Step 2: Run** — these should already pass with stores implemented (Task 3+4 done). If not, debug stores first.

**Step 3: Modify `main.py`** — add after tool registry init:

```python
from jaraxxus.memory.codex import CodexStore
from jaraxxus.memory.history_store import HistoryStore

# Memory Lake
log.info(f"Opening Codex at {config.codex_dir} ...")
codex = CodexStore(path=config.codex_dir, model_name=config.embedding_model)
log.info("Codex ready.")

history_db_path = str(Path(config.log_dir) / "history.db")
log.info(f"Opening HistoryStore at {history_db_path} ...")
history_store = HistoryStore(history_db_path)
await history_store.init()
log.info("HistoryStore ready.")
```

Pass to `create_app`:
```python
app = create_app(config=config, llm=llm, tools=tools, history_store=history_store)
```

Wrap `server.serve()` in try/finally:
```python
try:
    await server.serve()
finally:
    log.info("Shutting down memory stores...")
    await history_store.close()
    codex.close()
```

**Step 4:** `.venv/bin/pytest tests/ -q` → all pass

**Step 5: Commit:**
```bash
git add main.py tests/test_boot.py
git commit -m "feat(boot): init CodexStore and HistoryStore at startup, close on shutdown"
```

---

## Task 8: Build Graph with Codex Support

**Files:** `jaraxxus/agent/graph.py` (modify), `tests/test_graph.py` (modify)

**Step 1: Write failing tests** — add to `tests/test_graph.py`:

```python
from jaraxxus.memory.codex import CodexStore


@pytest.mark.asyncio
async def test_graph_stores_lesson_in_codex_on_success(tmp_path):
    plan = '{"type": "plan", "steps": [{"step": 1, "tool": "echo_tool", "args": {"msg": "hi"}, "rationale": "test"}]}'
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=plan))
    mock_tool = AsyncMock(return_value={"success": True, "result": "hi"})
    codex = CodexStore(path=str(tmp_path / "codex"))
    graph = build_graph(llm=mock_llm, tools={"echo_tool": mock_tool}, config=CFG, codex=codex)
    state = make_initial_state("say hi using echo_tool")
    result = await graph.ainvoke(state)
    assert result["step_history"][0]["success"] is True
    lessons = await codex.query_similar("say hi using echo_tool", top_k=1)
    assert len(lessons) == 1
    codex.close()


@pytest.mark.asyncio
async def test_graph_without_codex_unchanged():
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content='{"type": "direct", "content": "Paris"}'))
    graph = build_graph(llm=mock_llm, tools={}, config=CFG)
    state = make_initial_state("What is the capital of France?")
    result = await graph.ainvoke(state)
    assert result["current_plan"][0]["type"] == "direct"
```

**Step 2: Run to verify failure:**
```bash
.venv/bin/pytest tests/test_graph.py -v -k "codex"
```

**Step 3: Modify `jaraxxus/agent/graph.py`** — change signature:

```python
def build_graph(llm, tools: dict, config: Config, codex=None):
    factory = NodeFactory(llm=llm, tools=tools, config=config, codex=codex)
    # ... rest unchanged
```

**Step 4:** `.venv/bin/pytest tests/test_graph.py -v` → all pass

**Step 5:** `.venv/bin/pytest tests/ -q` → all pass (count will be higher than 68)

**Step 6: Commit:**
```bash
git add jaraxxus/agent/graph.py tests/test_graph.py
git commit -m "feat(graph): build_graph accepts optional CodexStore, forwards to NodeFactory"
```

---

## Task 9: Phase 2 Smoke Tests and Final Verification

**Files:** `tests/test_phase2_smoke.py` (create)

**Step 1: Create `tests/test_phase2_smoke.py`:**

```python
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
```

**Step 2: Run:**
```bash
.venv/bin/pytest tests/test_phase2_smoke.py -v
```
Expected: 3 PASSED

**Step 3: Run full suite:**
```bash
.venv/bin/pytest tests/ -v --tb=short
```
Expected: all tests pass. Final count should be ~110+ (68 Phase 1 + ~45 Phase 2).

**Step 4: Restart service and verify:**
```bash
sudo systemctl restart jaraxxus
sleep 3
curl -sk https://localhost:8888/status | python3 -m json.tool
```

Boot logs should show:
```
Opening Codex at /home/taylo/.jaraxxus/codex/ ...
Codex ready.
Opening HistoryStore at /home/taylo/.jaraxxus/logs/history.db ...
HistoryStore ready.
```

**Step 5: Final commit:**
```bash
git add tests/test_phase2_smoke.py
git commit -m "feat: Phase 2 complete — Memory Lake (LanceDB Codex + SQLite History)"
```

---

## Quick Reference

```bash
# Run all tests
.venv/bin/pytest tests/ -v

# Phase 2 tests only
.venv/bin/pytest tests/test_codex.py tests/test_history_store.py tests/test_boot.py tests/test_phase2_smoke.py -v

# Inspect Codex
.venv/bin/python -c "
import asyncio
from jaraxxus.memory.codex import CodexStore
c = CodexStore('/home/taylo/.jaraxxus/codex')
r = asyncio.run(c.query_similar('file operations', top_k=5))
[print(x['task_description'], '->', x['solution_summary']) for x in r]
c.close()
"

# Inspect HistoryStore
.venv/bin/python -c "
import asyncio
from jaraxxus.memory.history_store import HistoryStore
hs = HistoryStore('/home/taylo/.jaraxxus/logs/history.db')
asyncio.run(hs.init())
[print(r) for r in asyncio.run(hs.get())]
asyncio.run(hs.close())
"
```

# Jaraxxus Phase 4 — The Forge: Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Enable Jaraxxus to create, validate, persist, and use new MCP tools at runtime — building capabilities it doesn't have to accomplish tasks it's never seen.

**Architecture:** When the orchestrator plans a step requiring a tool that doesn't exist, the Forge pipeline activates: the orchestrator specs the tool (consulting Alexandria docs cache + Codex episodic memory), Node B (Qwen-Coder) writes the code, the sandbox validates it, and on success it's persisted to disk, registered in the CapabilityRegistry, and immediately available. The Pi maintains crash recovery state. Failed forges feed into the existing lifeline escalation.

**Tech Stack:** LanceDB (Alexandria), FastMCP (tool server pattern), httpx (docs fetcher), existing sandbox/run_code, existing node_b_generate, existing CapabilityRegistry + manifest.json

---

### Task 1: ToolSpec Dataclass + Validation

**Files:**
- Create: `jaraxxus/forge/__init__.py`
- Create: `jaraxxus/forge/spec.py`
- Create: `tests/test_forge_spec.py`

**Step 1: Write the failing tests**

```python
"""Tests for ToolSpec dataclass and validation."""
import pytest
from jaraxxus.forge.spec import ToolSpec, FunctionSpec, validate_spec


def test_tool_spec_creation():
    spec = ToolSpec(
        name="network_scanner",
        description="Scan local network for devices",
        functions=[FunctionSpec(
            name="scan_network",
            description="ARP scan a subnet",
            args={"subnet": "str"},
            returns="list[dict]",
        )],
    )
    assert spec.name == "network_scanner"
    assert len(spec.functions) == 1


def test_validate_spec_passes_valid():
    spec = ToolSpec(
        name="test_tool",
        description="A test tool",
        functions=[FunctionSpec(
            name="do_thing",
            description="Does a thing",
            args={"input": "str"},
            returns="dict",
        )],
    )
    errors = validate_spec(spec)
    assert errors == []


def test_validate_spec_fails_empty_name():
    spec = ToolSpec(name="", description="x", functions=[])
    errors = validate_spec(spec)
    assert any("name" in e.lower() for e in errors)


def test_validate_spec_fails_no_functions():
    spec = ToolSpec(name="x", description="x", functions=[])
    errors = validate_spec(spec)
    assert any("function" in e.lower() for e in errors)


def test_validate_spec_fails_duplicate_function_names():
    spec = ToolSpec(
        name="x", description="x",
        functions=[
            FunctionSpec(name="dupe", description="a", args={}, returns="str"),
            FunctionSpec(name="dupe", description="b", args={}, returns="str"),
        ],
    )
    errors = validate_spec(spec)
    assert any("duplicate" in e.lower() for e in errors)


def test_tool_spec_to_dict():
    spec = ToolSpec(
        name="test", description="test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "int"}, returns="str")],
        dependencies=["httpx"],
        test_inputs={"x": 1},
        constraints=["LAN only"],
    )
    d = spec.to_dict()
    assert d["name"] == "test"
    assert d["dependencies"] == ["httpx"]
    assert d["functions"][0]["name"] == "f"


def test_tool_spec_from_dict():
    d = {
        "name": "test", "description": "test",
        "functions": [{"name": "f", "description": "d", "args": {"x": "int"}, "returns": "str"}],
    }
    spec = ToolSpec.from_dict(d)
    assert spec.name == "test"
    assert spec.functions[0].name == "f"
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_forge_spec.py -v
```
Expected: ImportError

**Step 3: Write implementation**

Create `jaraxxus/forge/__init__.py` (empty).

Create `jaraxxus/forge/spec.py`:
```python
"""Tool specification schema for the Forge pipeline."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class FunctionSpec:
    name: str
    description: str
    args: dict[str, str]           # {arg_name: type_hint_string}
    returns: str                    # Return type description


@dataclass
class ToolSpec:
    name: str
    description: str
    functions: list[FunctionSpec]
    dependencies: list[str] = field(default_factory=list)
    test_inputs: dict = field(default_factory=dict)
    expected_output_shape: dict = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    reference_docs: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "functions": [
                {"name": f.name, "description": f.description,
                 "args": f.args, "returns": f.returns}
                for f in self.functions
            ],
            "dependencies": self.dependencies,
            "test_inputs": self.test_inputs,
            "expected_output_shape": self.expected_output_shape,
            "constraints": self.constraints,
            "reference_docs": self.reference_docs,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ToolSpec:
        functions = [
            FunctionSpec(
                name=f["name"], description=f["description"],
                args=f.get("args", {}), returns=f.get("returns", ""),
            )
            for f in d.get("functions", [])
        ]
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            functions=functions,
            dependencies=d.get("dependencies", []),
            test_inputs=d.get("test_inputs", {}),
            expected_output_shape=d.get("expected_output_shape", {}),
            constraints=d.get("constraints", []),
            reference_docs=d.get("reference_docs", ""),
        )


def validate_spec(spec: ToolSpec) -> list[str]:
    """Return list of validation error strings. Empty list = valid."""
    errors = []
    if not spec.name or not spec.name.strip():
        errors.append("Tool name must not be empty")
    if not spec.functions:
        errors.append("Tool must have at least one function")
    seen = set()
    for f in spec.functions:
        if f.name in seen:
            errors.append(f"Duplicate function name: {f.name}")
        seen.add(f.name)
    return errors
```

**Step 4: Run tests**
```bash
pytest tests/test_forge_spec.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/forge/ tests/test_forge_spec.py
git commit -m "feat(forge): add ToolSpec dataclass with validation"
```

---

### Task 2: Manifest — Persistent Tool Registry

**Files:**
- Create: `jaraxxus/forge/manifest.py`
- Create: `tests/test_manifest.py`

**Step 1: Write the failing tests**

```python
"""Tests for the tool manifest — persistent registry of all tools."""
import json
import pytest
from jaraxxus.forge.manifest import Manifest


def test_manifest_create_with_builtins(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    assert m.get("filesystem") is not None
    assert m.get("sandbox") is not None
    assert m.get("filesystem")["type"] == "builtin"


def test_manifest_add_forged_tool(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(
        name="test_tool", tool_type="forged",
        path="mcp_servers/test_tool/server.py",
        functions=["do_thing"],
        description="A test tool",
        source_docs=["github:example/repo"],
    )
    entry = m.get("test_tool")
    assert entry is not None
    assert entry["type"] == "forged"
    assert entry["functions"] == ["do_thing"]


def test_manifest_extend_tool(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    m.extend_tool("t", ["f2", "f3"])
    entry = m.get("t")
    assert entry["functions"] == ["f1", "f2", "f3"]


def test_manifest_remove_tool(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    m.remove_tool("t")
    assert m.get("t") is None


def test_manifest_save_and_load(tmp_path):
    path = tmp_path / "manifest.json"
    m = Manifest(path=path)
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    m.save()
    m2 = Manifest(path=path)
    assert m2.get("t") is not None


def test_manifest_get_builtin_only(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    builtins = m.get_builtin_only()
    assert "filesystem" in builtins
    assert "t" not in builtins


def test_manifest_all_tools(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    all_tools = m.all_tools()
    assert "filesystem" in all_tools
    assert "t" in all_tools
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_manifest.py -v
```
Expected: ImportError

**Step 3: Write implementation**

```python
"""Manifest — persistent JSON registry of all tools (built-in + forged)."""
from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path

_log = logging.getLogger(__name__)

_BUILTINS = {
    "filesystem": {
        "type": "builtin",
        "path": "mcp_servers/filesystem/server.py",
        "functions": ["read_file", "write_file", "list_directory", "create_directory"],
    },
    "sandbox": {
        "type": "builtin",
        "path": "mcp_servers/sandbox/server.py",
        "functions": ["run_code"],
    },
}


class Manifest:
    def __init__(self, path: str | Path = "mcp_servers/manifest.json") -> None:
        self._path = Path(path)
        self._tools: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text())
                self._tools = data.get("tools", {})
            except (json.JSONDecodeError, KeyError) as e:
                _log.warning("Manifest load failed (%s), starting fresh", e)
                self._tools = {}
        # Ensure builtins always present
        for name, entry in _BUILTINS.items():
            if name not in self._tools:
                self._tools[name] = dict(entry)

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "last_updated": datetime.now().isoformat(),
            "tools": self._tools,
        }
        self._path.write_text(json.dumps(data, indent=2))

    def get(self, name: str) -> dict | None:
        return self._tools.get(name)

    def add_tool(
        self, name: str, tool_type: str, path: str,
        functions: list[str], description: str = "",
        source_docs: list[str] | None = None,
    ) -> None:
        now = datetime.now().isoformat()
        self._tools[name] = {
            "type": tool_type,
            "path": path,
            "functions": functions,
            "description": description,
            "created": now,
            "last_extended": now,
            "forge_count": 1,
            "source_docs": source_docs or [],
        }
        self.save()

    def extend_tool(self, name: str, new_functions: list[str]) -> None:
        entry = self._tools.get(name)
        if entry is None:
            return
        existing = entry.get("functions", [])
        entry["functions"] = existing + [f for f in new_functions if f not in existing]
        entry["last_extended"] = datetime.now().isoformat()
        entry["forge_count"] = entry.get("forge_count", 0) + 1
        self.save()

    def remove_tool(self, name: str) -> None:
        self._tools.pop(name, None)
        self.save()

    def get_builtin_only(self) -> dict[str, dict]:
        return {k: v for k, v in self._tools.items() if v.get("type") == "builtin"}

    def all_tools(self) -> dict[str, dict]:
        return dict(self._tools)
```

**Step 4: Run tests**
```bash
pytest tests/test_manifest.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/forge/manifest.py tests/test_manifest.py
git commit -m "feat(forge): add Manifest for persistent tool registry"
```

---

### Task 3: Alexandria — Documentation Cache

**Files:**
- Create: `jaraxxus/memory/alexandria.py`
- Create: `tests/test_alexandria.py`

**Step 1: Write the failing tests**

```python
"""Tests for Alexandria — the documentation cache."""
import pytest
from jaraxxus.memory.alexandria import AlexandriaStore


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


async def test_query_empty_returns_empty(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    results = await store.query("anything", top_k=3)
    assert results == []


async def test_store_updates_last_accessed(tmp_path):
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    await store.store_doc(source="test", version="1", topic="t", content="c")
    results = await store.query("c", top_k=1)
    assert results[0]["times_used"] >= 1


async def test_prune_removes_old_unused(tmp_path):
    import time
    store = AlexandriaStore(path=str(tmp_path / "alexandria"))
    # Store with artificially old timestamp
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
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_alexandria.py -v
```
Expected: ImportError

**Step 3: Write implementation**

`jaraxxus/memory/alexandria.py` — modeled closely on `codex.py` but for documentation:

```python
"""Alexandria — LanceDB-backed documentation cache.

Stores library/API documentation for the Forge pipeline's research phase.
Semantic search via NPUEmbedder. LRU pruning for bounded growth.
"""
from __future__ import annotations
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import lancedb
from jaraxxus.memory.embedder import NPUEmbedder

_log = logging.getLogger(__name__)
_EMBED_DIM = 384


class AlexandriaStore:
    TABLE_NAME = "docs"

    def __init__(
        self,
        path: str,
        embedder: NPUEmbedder | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._path = path
        self._embedder = embedder or NPUEmbedder(onnx_path=None, model_name=model_name)
        Path(path).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(path)
        self._table: Any | None = None
        self._ensure_table()

    def _ensure_table(self) -> None:
        if self.TABLE_NAME in self._db.list_tables().tables:
            self._table = self._db.open_table(self.TABLE_NAME)
        else:
            seed = self._make_row("__seed__", "", "", "", [0.0] * _EMBED_DIM)
            self._table = self._db.create_table(self.TABLE_NAME, data=[seed])
            self._table.delete("source = '__seed__'")

    @staticmethod
    def _make_row(source, version, topic, content, embedding) -> dict:
        return {
            "id": str(uuid.uuid4()),
            "source": source,
            "version": version,
            "topic": topic,
            "content": content[:4000],
            "vector": embedding,
            "last_accessed": time.time(),
            "times_used": 0,
        }

    async def store_doc(
        self, source: str, version: str, topic: str, content: str,
    ) -> str:
        embedding = self._embedder.embed(content[:1000])
        row = self._make_row(source, version, topic, content, embedding)
        row["times_used"] = 1
        self._table.add([row])
        return row["id"]

    async def query(self, text: str, top_k: int = 3) -> list[dict]:
        try:
            count = self._table.count_rows()
        except Exception:
            return []
        if count == 0:
            return []
        query_vec = self._embedder.embed(text)
        results = self._table.search(query_vec).limit(min(top_k, count)).to_list()
        # Update access metadata
        for row in results:
            try:
                self._table.update(
                    where=f"id = '{row['id']}'",
                    values={"last_accessed": time.time(), "times_used": row.get("times_used", 0) + 1},
                )
            except Exception:
                pass
        return [
            {
                "id": row["id"],
                "source": row["source"],
                "version": row["version"],
                "topic": row["topic"],
                "content": row["content"],
                "times_used": row.get("times_used", 0) + 1,
                "last_accessed": row.get("last_accessed", 0),
            }
            for row in results
        ]

    async def prune(self, max_age_days: int = 30, min_uses: int = 2) -> int:
        cutoff = time.time() - (max_age_days * 86400)
        try:
            count_before = self._table.count_rows()
            self._table.delete(f"last_accessed < {cutoff} AND times_used < {min_uses}")
            count_after = self._table.count_rows()
            pruned = count_before - count_after
            if pruned > 0:
                _log.info("Alexandria pruned %d stale entries", pruned)
            return pruned
        except Exception as e:
            _log.warning("Alexandria prune failed: %s", e)
            return 0

    def close(self) -> None:
        self._table = None
        self._db = None
```

**Step 4: Run tests**
```bash
pytest tests/test_alexandria.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/memory/alexandria.py tests/test_alexandria.py
git commit -m "feat(memory): add Alexandria documentation cache"
```

---

### Task 4: Documentation Fetcher — Read-Only HTTP GET

**Files:**
- Create: `jaraxxus/tools/docs_fetcher.py`
- Create: `tests/test_docs_fetcher.py`

**Step 1: Write the failing tests**

```python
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
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_docs_fetcher.py -v
```
Expected: ImportError

**Step 3: Write implementation**

```python
"""Documentation fetcher — read-only HTTP GET for library/API docs.

Used by the Forge pipeline's SPEC phase to research APIs before generating tool specs.
Enforces read-only constraint: only GET requests, never POST/PUT/DELETE.
"""
from __future__ import annotations
import logging

import httpx

_log = logging.getLogger(__name__)

MAX_CONTENT_SIZE = 50_000  # 50KB max per fetch
_TIMEOUT = 15.0


async def fetch_docs(url: str) -> str | None:
    """Fetch documentation from a URL. Returns content string or None on failure."""
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            content = resp.text
            if len(content) > MAX_CONTENT_SIZE:
                content = content[:MAX_CONTENT_SIZE] + "\n[... truncated ...]"
            return content
    except Exception as e:
        _log.warning("Docs fetch failed for %s: %s", url, e)
        return None
```

**Step 4: Run tests**
```bash
pytest tests/test_docs_fetcher.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/tools/docs_fetcher.py tests/test_docs_fetcher.py
git commit -m "feat(tools): add read-only documentation fetcher"
```

---

### Task 5: Forge Builder — Node B Code Generation

**Files:**
- Create: `jaraxxus/forge/builder.py`
- Create: `tests/test_forge_builder.py`

**Step 1: Write the failing tests**

```python
"""Tests for the Forge builder — generates MCP server code via Node B."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from jaraxxus.forge.spec import ToolSpec, FunctionSpec
from jaraxxus.forge.builder import build_tool_code, _build_prompt


def test_build_prompt_includes_spec():
    spec = ToolSpec(
        name="test_tool", description="A test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "str"}, returns="str")],
    )
    prompt = _build_prompt(spec)
    assert "test_tool" in prompt
    assert "FastMCP" in prompt
    assert "f" in prompt


def test_build_prompt_includes_reference_docs():
    spec = ToolSpec(
        name="t", description="d",
        functions=[FunctionSpec(name="f", description="d", args={}, returns="str")],
        reference_docs="GET /api/v2/robot/state returns JSON...",
    )
    prompt = _build_prompt(spec)
    assert "GET /api/v2/robot/state" in prompt


@pytest.mark.asyncio
async def test_build_tool_code_returns_source():
    from jaraxxus.forge.builder import build_tool_code
    from jaraxxus.config import Config
    spec = ToolSpec(
        name="test_tool", description="A test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "str"}, returns="str")],
    )
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "from mcp.server.fastmcp import FastMCP\nmcp = FastMCP('test')"}}]
    }
    mock_resp.raise_for_status = MagicMock()
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        code = await build_tool_code(spec, config=Config())
    assert code is not None
    assert "FastMCP" in code


@pytest.mark.asyncio
async def test_build_tool_code_returns_none_on_failure():
    from jaraxxus.forge.builder import build_tool_code
    from jaraxxus.config import Config
    spec = ToolSpec(name="t", description="d",
                    functions=[FunctionSpec(name="f", description="d", args={}, returns="str")])
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("Node B offline")
        )
        code = await build_tool_code(spec, config=Config())
    assert code is None
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_forge_builder.py -v
```
Expected: ImportError

**Step 3: Write implementation**

```python
"""Forge builder — generates MCP server code via Node B (Qwen-Coder).

The orchestrator provides a ToolSpec. This module constructs a focused prompt
and sends it to Node B for code generation. Returns raw Python source or None.
"""
from __future__ import annotations
import logging

import httpx
from jaraxxus.config import Config
from jaraxxus.forge.spec import ToolSpec
from jaraxxus.identity import build_coder_prompt

_log = logging.getLogger(__name__)
_TIMEOUT = 60.0

_BOILERPLATE_EXAMPLE = '''
from __future__ import annotations
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("{name}")


async def {func_name}({args_sig}) -> dict:
    """Implement the tool logic here."""
    # ... implementation ...
    return {{"success": True, "result": "..."}}


@mcp.tool()
async def mcp_{func_name}({args_sig}) -> str:
    result = await {func_name}({args_pass})
    return str(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


def _build_prompt(spec: ToolSpec, boilerplate: str = _BOILERPLATE_EXAMPLE) -> str:
    """Construct the prompt for Node B from a ToolSpec."""
    functions_desc = ""
    for f in spec.functions:
        args_str = ", ".join(f"{k}: {v}" for k, v in f.args.items())
        functions_desc += f"\n- {f.name}({args_str}) -> {f.returns}: {f.description}"

    parts = [
        build_coder_prompt(),
        f"\nWrite a complete FastMCP server for: {spec.name}",
        f"Description: {spec.description}",
        f"Functions to implement:{functions_desc}",
    ]
    if spec.dependencies:
        parts.append(f"Allowed imports: {', '.join(spec.dependencies)}")
    if spec.constraints:
        parts.append(f"Constraints: {'; '.join(spec.constraints)}")
    if spec.reference_docs:
        parts.append(f"\nAPI Reference:\n{spec.reference_docs[:3000]}")
    parts.append(f"\nFollow this FastMCP pattern:\n{boilerplate}")
    parts.append("\nOutput ONLY the complete server.py file. No commentary.")
    return "\n".join(parts)


async def build_tool_code(spec: ToolSpec, config: Config) -> str | None:
    """Send spec to Node B for code generation. Returns source code or None."""
    prompt = _build_prompt(spec)
    coder = config.models.get("coder", config.models["orchestrator"])
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(
                f"{coder.url}/chat/completions",
                json={
                    "model": coder.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": coder.temperature,
                    "max_tokens": coder.max_tokens,
                },
                headers={"Authorization": f"Bearer {coder.api_key}"},
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            # Strip markdown fences if present
            if content.startswith("```"):
                lines = content.split("\n")
                lines = [l for l in lines if not l.startswith("```")]
                content = "\n".join(lines)
            return content.strip()
    except Exception as e:
        _log.warning("Forge build failed: %s", e)
        return None
```

**Step 4: Run tests**
```bash
pytest tests/test_forge_builder.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/forge/builder.py tests/test_forge_builder.py
git commit -m "feat(forge): add builder — Node B code generation from ToolSpec"
```

---

### Task 6: Forge Validator — Sandbox Validation Pipeline

**Files:**
- Create: `jaraxxus/forge/validator.py`
- Create: `tests/test_forge_validator.py`

**Step 1: Write the failing tests**

```python
"""Tests for the Forge validator — sandbox validation of generated code."""
import pytest
from jaraxxus.forge.validator import validate_tool_code


@pytest.mark.asyncio
async def test_validate_valid_code():
    code = '''
from __future__ import annotations
async def scan_network(subnet: str = "192.168.1.0/24") -> dict:
    return {"success": True, "result": [{"ip": "192.168.1.1", "mac": "aa:bb:cc:dd:ee:ff"}]}
'''
    result = await validate_tool_code(code, test_inputs={"subnet": "192.168.1.0/24"})
    assert result["valid"] is True


@pytest.mark.asyncio
async def test_validate_syntax_error():
    code = "def broken(:\n    pass"
    result = await validate_tool_code(code)
    assert result["valid"] is False
    assert "syntax" in result["error"].lower() or "invalid" in result["error"].lower()


@pytest.mark.asyncio
async def test_validate_import_error():
    code = "import nonexistent_library_xyz\ndef f(): pass"
    result = await validate_tool_code(code)
    assert result["valid"] is False
    assert "error" in result


@pytest.mark.asyncio
async def test_validate_returns_error_detail():
    code = "raise RuntimeError('deliberate crash')"
    result = await validate_tool_code(code)
    assert result["valid"] is False
    assert "deliberate crash" in result.get("error", "")
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_forge_validator.py -v
```
Expected: ImportError

**Step 3: Write implementation**

```python
"""Forge validator — sandbox validation of generated MCP server code.

Validates:
  1. Syntax check (compile)
  2. Import check (exec in subprocess)
  3. Dry-run with test inputs (if provided)
"""
from __future__ import annotations
import logging
from mcp_servers.sandbox.server import run_code

_log = logging.getLogger(__name__)


async def validate_tool_code(
    code: str,
    test_inputs: dict | None = None,
    timeout: int = 15,
) -> dict:
    """Validate tool code in sandbox. Returns {"valid": bool, "error": str}."""
    # Step 1: Syntax check via compile
    try:
        compile(code, "<forge>", "exec")
    except SyntaxError as e:
        return {"valid": False, "error": f"Syntax error: {e}"}

    # Step 2: Import check — run the code in a subprocess
    import_test = code + "\nprint('__FORGE_IMPORT_OK__')"
    result = await run_code(import_test, language="python", timeout=timeout)
    if not result.get("success"):
        return {
            "valid": False,
            "error": result.get("error", "") or result.get("stderr", ""),
        }
    if "__FORGE_IMPORT_OK__" not in result.get("stdout", ""):
        return {
            "valid": False,
            "error": f"Import check: unexpected output: {result.get('stderr', '')}",
        }

    # Step 3: Dry-run with test inputs (if provided)
    if test_inputs:
        # Find the first async function and call it
        import ast
        try:
            tree = ast.parse(code)
        except SyntaxError:
            pass  # already caught above
        else:
            func_names = [
                node.name for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not node.name.startswith("mcp_")
                and not node.name.startswith("_")
            ]
            if func_names:
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in test_inputs.items())
                test_code = code + f"""
import asyncio
async def __forge_test__():
    result = await {func_names[0]}({args_str})
    print("__FORGE_TEST_OK__", type(result).__name__)
asyncio.run(__forge_test__())
"""
                test_result = await run_code(test_code, language="python", timeout=timeout)
                if not test_result.get("success"):
                    return {
                        "valid": False,
                        "error": f"Dry-run failed: {test_result.get('error', '') or test_result.get('stderr', '')}",
                    }

    return {"valid": True, "error": ""}
```

**Step 4: Run tests**
```bash
pytest tests/test_forge_validator.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/forge/validator.py tests/test_forge_validator.py
git commit -m "feat(forge): add validator — sandbox validation pipeline"
```

---

### Task 7: Forge Persister — Write to Disk + Register

**Files:**
- Create: `jaraxxus/forge/persister.py`
- Create: `tests/test_forge_persister.py`

**Step 1: Write the failing tests**

```python
"""Tests for the Forge persister — writes validated tools to disk."""
import pytest
from pathlib import Path
from jaraxxus.forge.persister import persist_tool
from jaraxxus.forge.manifest import Manifest
from jaraxxus.forge.spec import ToolSpec, FunctionSpec
from jaraxxus.tools.registry import CapabilityRegistry


@pytest.mark.asyncio
async def test_persist_creates_directory_and_file(tmp_path):
    manifest = Manifest(path=tmp_path / "manifest.json")
    registry = CapabilityRegistry()
    spec = ToolSpec(
        name="test_tool", description="A test",
        functions=[FunctionSpec(name="f", description="d", args={}, returns="str")],
    )
    code = "async def f(): return {'success': True}"
    result = await persist_tool(
        spec=spec, code=code,
        manifest=manifest, registry=registry,
        mcp_root=tmp_path / "mcp_servers",
    )
    assert result["success"] is True
    assert (tmp_path / "mcp_servers" / "test_tool" / "server.py").exists()
    assert manifest.get("test_tool") is not None
    assert registry.get("test_tool") is not None


@pytest.mark.asyncio
async def test_persist_extend_adds_to_existing(tmp_path):
    manifest = Manifest(path=tmp_path / "manifest.json")
    registry = CapabilityRegistry()
    # First forge
    spec1 = ToolSpec(
        name="t", description="d",
        functions=[FunctionSpec(name="f1", description="d", args={}, returns="str")],
    )
    await persist_tool(spec=spec1, code="async def f1(): pass",
                       manifest=manifest, registry=registry,
                       mcp_root=tmp_path / "mcp_servers")
    # Extend
    spec2 = ToolSpec(
        name="t", description="d",
        functions=[FunctionSpec(name="f1", description="d", args={}, returns="str"),
                   FunctionSpec(name="f2", description="d", args={}, returns="str")],
    )
    await persist_tool(spec=spec2, code="async def f1(): pass\nasync def f2(): pass",
                       manifest=manifest, registry=registry,
                       mcp_root=tmp_path / "mcp_servers")
    entry = manifest.get("t")
    assert "f2" in entry["functions"]
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_forge_persister.py -v
```
Expected: ImportError

**Step 3: Write implementation**

```python
"""Forge persister — writes validated tool code to disk and registers it."""
from __future__ import annotations
import logging
from pathlib import Path

from jaraxxus.forge.manifest import Manifest
from jaraxxus.forge.spec import ToolSpec
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor

_log = logging.getLogger(__name__)


async def persist_tool(
    spec: ToolSpec,
    code: str,
    manifest: Manifest,
    registry: CapabilityRegistry,
    mcp_root: str | Path = "mcp_servers",
) -> dict:
    """Write tool to disk, update manifest, register in CapabilityRegistry."""
    mcp_root = Path(mcp_root)
    tool_dir = mcp_root / spec.name
    tool_dir.mkdir(parents=True, exist_ok=True)
    server_path = tool_dir / "server.py"

    # Write code
    server_path.write_text(code)
    _log.info("Forge persisted: %s → %s", spec.name, server_path)

    # Update manifest
    func_names = [f.name for f in spec.functions]
    existing = manifest.get(spec.name)
    if existing and existing.get("type") == "forged":
        # EXTEND mode — add new functions
        new_funcs = [f for f in func_names if f not in existing.get("functions", [])]
        if new_funcs:
            manifest.extend_tool(spec.name, new_funcs)
    else:
        # CREATE mode
        manifest.add_tool(
            name=spec.name,
            tool_type="forged",
            path=str(server_path),
            functions=func_names,
            description=spec.description,
            source_docs=[spec.reference_docs] if spec.reference_docs else [],
        )

    # Register in CapabilityRegistry
    registry.register(CapabilityDescriptor(
        name=spec.name,
        description=spec.description,
        capability_tags=[],
        specialist_node="orchestrator",
        metadata={"forged": True, "functions": func_names},
    ))

    return {"success": True, "path": str(server_path)}
```

**Step 4: Run tests**
```bash
pytest tests/test_forge_persister.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/forge/persister.py tests/test_forge_persister.py
git commit -m "feat(forge): add persister — writes tools to disk and registers"
```

---

### Task 8: Wire Forge into Agent Graph — forge_node + Detection

**Files:**
- Modify: `jaraxxus/agent/nodes.py`
- Modify: `jaraxxus/agent/graph.py`
- Modify: `jaraxxus/agent/state.py`
- Create: `tests/test_forge_integration.py`

This is the integration task — the Forge becomes part of the LangGraph state machine.

**Step 1: Write the failing tests**

```python
"""Integration tests for the Forge within the agent graph."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from jaraxxus.forge.spec import ToolSpec, FunctionSpec


def test_delegate_detects_missing_tool():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(
        llm=MagicMock(), tools={}, config=Config(),
    )
    state = {
        "current_plan": [{"step": 1, "tool": "nonexistent_tool", "args": {}}],
        "active_step_index": 0,
        "messages": [],
    }
    route = factory.delegate_node(state)
    assert route == "forge"


def test_delegate_routes_existing_tool_to_execute():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(
        llm=MagicMock(), tools={"read_file": AsyncMock()}, config=Config(),
    )
    state = {
        "current_plan": [{"step": 1, "tool": "read_file", "args": {}}],
        "active_step_index": 0,
        "messages": [],
    }
    route = factory.delegate_node(state)
    assert route == "execute"
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_forge_integration.py -v
```
Expected: "forge" assertion fails (delegate currently returns "execute" for all non-end cases)

**Step 3: Modify `delegate_node` in `nodes.py`**

Update `delegate_node` to check if the current step's tool exists in the registry:

```python
def delegate_node(self, state: AgentState) -> str:
    """Pure router — returns edge label. No LLM calls."""
    plan = state.get("current_plan", [])
    if not plan:
        return "end"
    if plan[0].get("type") == "direct":
        return "end"
    idx = state.get("active_step_index", 0)
    if idx >= len(plan):
        return "end"
    # Phase 4: Check if the tool exists
    step = plan[idx]
    tool_name = step.get("tool")
    if tool_name and tool_name not in self._tools:
        return "forge"
    return "execute"
```

**Step 4: Add `forge_node` to `NodeFactory` in `nodes.py`**

Add the forge node method that orchestrates the full pipeline:

```python
async def forge_node(self, state: AgentState) -> dict:
    """The Forge — create or extend a tool that doesn't exist yet."""
    from jaraxxus.forge.spec import ToolSpec, FunctionSpec, validate_spec
    from jaraxxus.forge.builder import build_tool_code
    from jaraxxus.forge.validator import validate_tool_code
    from jaraxxus.forge.persister import persist_tool

    plan = state["current_plan"]
    idx = state["active_step_index"]
    step = plan[idx]
    tool_name = step.get("tool", "unknown")

    # Ask the LLM to produce a tool spec
    spec_prompt = (
        f"You need to create a tool called '{tool_name}'. "
        f"The plan step is: {json.dumps(step)}\n"
        f"Output a JSON tool spec with keys: name, description, functions "
        f"(list of {{name, description, args, returns}}), dependencies, "
        f"test_inputs, constraints.\n"
        f"Output ONLY valid JSON."
    )
    messages = [SystemMessage(content=self._system_prompt)]
    messages.append(SystemMessage(content=spec_prompt))
    response = self._llm.invoke(messages)
    content = response.content if hasattr(response, "content") else str(response)

    # Parse spec
    try:
        start = content.find("{")
        end = content.rfind("}") + 1
        spec_dict = json.loads(content[start:end])
        spec = ToolSpec.from_dict(spec_dict)
    except Exception as e:
        return {
            "step_history": list(state.get("step_history", [])) + [{
                "step": "forge", "tool": tool_name,
                "result": {"success": False, "error": f"Spec parse failed: {e}"},
                "success": False, "error": str(e),
                "timestamp": datetime.now().isoformat(),
            }],
        }

    errors = validate_spec(spec)
    if errors:
        return {
            "step_history": list(state.get("step_history", [])) + [{
                "step": "forge", "tool": tool_name,
                "result": {"success": False, "error": f"Spec invalid: {errors}"},
                "success": False, "error": str(errors),
                "timestamp": datetime.now().isoformat(),
            }],
        }

    # Build code via Node B
    code = await build_tool_code(spec, self._config)
    if code is None:
        return {
            "step_history": list(state.get("step_history", [])) + [{
                "step": "forge", "tool": tool_name,
                "result": {"success": False, "error": "Node B code generation failed"},
                "success": False, "error": "Node B code generation failed",
                "timestamp": datetime.now().isoformat(),
            }],
        }

    # Validate in sandbox
    validation = await validate_tool_code(code, test_inputs=spec.test_inputs)
    if not validation["valid"]:
        return {
            "step_history": list(state.get("step_history", [])) + [{
                "step": "forge", "tool": tool_name,
                "result": {"success": False, "error": f"Validation failed: {validation['error']}"},
                "success": False, "error": validation["error"],
                "timestamp": datetime.now().isoformat(),
            }],
        }

    # Persist and register
    persist_result = await persist_tool(
        spec=spec, code=code,
        manifest=self._manifest, registry=self._registry,
    )

    # Register the tool functions so they're callable
    # Import the module dynamically and add to tools dict
    import importlib.util
    server_path = persist_result["path"]
    try:
        module_spec = importlib.util.spec_from_file_location(spec.name, server_path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        for func in spec.functions:
            fn = getattr(module, func.name, None)
            if fn is not None:
                self._tools[func.name] = fn
        # Also register under the tool_name the plan used
        if spec.functions:
            self._tools[tool_name] = getattr(module, spec.functions[0].name)
    except Exception as e:
        _log.warning("Forge: tool import failed: %s", e)

    _log.info("Forge complete: %s with functions %s",
              spec.name, [f.name for f in spec.functions])

    return {
        "step_history": list(state.get("step_history", [])) + [{
            "step": "forge", "tool": tool_name,
            "result": {"success": True, "forged": spec.name},
            "success": True, "error": "",
            "timestamp": datetime.now().isoformat(),
        }],
    }
```

**Step 5: Update `graph.py` to add forge node and edges**

Add `forge_node` registration and route `delegate → forge` edge:

In `build_graph()`, after existing node registrations:
```python
graph.add_node("forge", factory.forge_node)
```

Update the conditional edges from `plan` (via `delegate_node`):
```python
graph.add_conditional_edges(
    "plan",
    factory.delegate_node,
    {"execute": "execute", "forge": "forge", "end": END},
)

# forge goes to reflect (so retry logic applies)
graph.add_edge("forge", "reflect")
```

**Step 6: Update `AgentState` if needed** — add `forge_count: int` field.

**Step 7: Update `NodeFactory.__init__`** to accept `manifest` and `registry` params:
```python
def __init__(self, llm, tools, config, codex=None, embedder=None,
             manifest=None, registry=None):
    ...
    self._manifest = manifest
    self._registry = registry
```

**Step 8: Run tests**
```bash
pytest tests/test_forge_integration.py tests/test_graph.py -v
```
Expected: All PASS

**Step 9: Commit**
```bash
git add jaraxxus/agent/nodes.py jaraxxus/agent/graph.py jaraxxus/agent/state.py tests/test_forge_integration.py
git commit -m "feat(agent): wire Forge into LangGraph — delegate detects missing tools, forge_node creates them"
```

---

### Task 9: Pi Recovery Protocol — Heartbeat, Snapshot, Recovery

**Files:**
- Modify: `jaraxxus/watchdog/pi_server.py`
- Create: `tests/test_pi_recovery.py`

**Step 1: Write the failing tests**

```python
"""Tests for Pi crash recovery protocol."""
import pytest
import time
from unittest.mock import MagicMock
from fastapi.testclient import TestClient


def test_heartbeat_updates_timestamp():
    from jaraxxus.watchdog.pi_server import app, _last_heartbeat_ts
    with TestClient(app) as client:
        resp = client.post("/heartbeat", json={"tool_count": 5})
        assert resp.status_code == 200
    from jaraxxus.watchdog import pi_server
    assert pi_server._last_heartbeat_ts[0] > 0


def test_snapshot_stores_manifest():
    from jaraxxus.watchdog.pi_server import app
    with TestClient(app) as client:
        resp = client.post("/snapshot", json={
            "manifest": {"filesystem": {"type": "builtin"}}
        })
        assert resp.status_code == 200
    from jaraxxus.watchdog import pi_server
    assert "filesystem" in pi_server._last_good_manifest


def test_recovery_returns_empty_when_no_crash():
    from jaraxxus.watchdog.pi_server import app
    from jaraxxus.watchdog import pi_server
    pi_server._crash_log.clear()
    with TestClient(app) as client:
        resp = client.get("/recovery")
        data = resp.json()
        assert data["has_crash"] is False


def test_recovery_returns_crash_context():
    from jaraxxus.watchdog.pi_server import app
    from jaraxxus.watchdog import pi_server
    pi_server._crash_log.clear()
    pi_server._crash_log.append({
        "timestamp": time.time(),
        "failed_tool": "bad_tool",
        "error": "SegFault",
        "recommendation": "Exclude bad_tool",
    })
    pi_server._last_good_manifest = {"filesystem": {"type": "builtin"}}
    with TestClient(app) as client:
        resp = client.get("/recovery")
        data = resp.json()
        assert data["has_crash"] is True
        assert data["crash_context"]["failed_tool"] == "bad_tool"
        assert "filesystem" in data["last_good_manifest"]
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_pi_recovery.py -v
```
Expected: AttributeError (endpoints don't exist yet)

**Step 3: Add recovery endpoints to `pi_server.py`**

Add module-level state and three new endpoints after existing code:

```python
# Phase 4: Recovery state
_last_heartbeat_ts: list[float] = [0.0]  # mutable container for module-level update
_last_good_manifest: dict = {}
_crash_log: deque = deque(maxlen=5)


@app.post("/heartbeat")
async def heartbeat(data: dict):
    _last_heartbeat_ts[0] = time.time()
    return {"status": "ok"}


@app.post("/snapshot")
async def snapshot(data: dict):
    global _last_good_manifest
    _last_good_manifest = data.get("manifest", {})
    _log.info("Manifest snapshot received: %d tools", len(_last_good_manifest))
    return {"status": "snapshot_stored"}


@app.get("/recovery")
async def recovery():
    if not _crash_log:
        return {"has_crash": False, "crash_context": None, "last_good_manifest": _last_good_manifest}
    latest = _crash_log[-1]
    return {
        "has_crash": True,
        "crash_context": latest,
        "last_good_manifest": _last_good_manifest,
    }
```

**Step 4: Run tests**
```bash
pytest tests/test_pi_recovery.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/watchdog/pi_server.py tests/test_pi_recovery.py
git commit -m "feat(watchdog): add Pi recovery protocol — heartbeat, snapshot, crash context"
```

---

### Task 10: Boot Wiring — Manifest Loading + Pi Recovery Check

**Files:**
- Modify: `main.py`
- Modify: `jaraxxus/api/server.py`

**Step 1: Update `main.py`**

After existing Phase 3 wiring, add:

```python
from jaraxxus.forge.manifest import Manifest

# Phase 4: Load tool manifest
manifest = Manifest(path="mcp_servers/manifest.json")
log.info("Manifest loaded: %d tools (%d forged)",
         len(manifest.all_tools()),
         sum(1 for t in manifest.all_tools().values() if t.get("type") == "forged"))

# Phase 4: Check Pi for crash recovery
try:
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(f"{pi_url}/recovery")
        if resp.status_code == 200:
            recovery = resp.json()
            if recovery.get("has_crash"):
                crash = recovery["crash_context"]
                log.warning("CRASH RECOVERY: %s failed due to %s",
                            crash.get("failed_tool"), crash.get("error"))
                # Exclude the failed tool
                failed = crash.get("failed_tool")
                if failed:
                    manifest.remove_tool(failed)
                    log.warning("Excluded crashed tool: %s", failed)
except Exception as e:
    log.info("Pi recovery check skipped: %s", e)
```

Update `create_app` call to pass `manifest`:
```python
app = create_app(
    config=config, llm=llm, tools=tools,
    history_store=history_store, registry=registry,
    codex=codex, embedder=embedder, manifest=manifest,
)
```

Update `build_graph` (via `create_app`) to pass `manifest` and `registry` to `NodeFactory`.

**Step 2: Run boot + full tests**
```bash
pytest tests/ -q
```
Expected: All PASS

**Step 3: Commit**
```bash
git add main.py jaraxxus/api/server.py
git commit -m "feat(boot): load manifest + Pi crash recovery on startup"
```

---

### Task 11: Heartbeat Background Task

**Files:**
- Modify: `main.py`

Add a background asyncio task that sends heartbeats to the Pi every 30s:

```python
async def _heartbeat_loop(pi_url: str, manifest: Manifest):
    """Send periodic heartbeat to Pi watchdog."""
    import httpx
    while True:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{pi_url}/heartbeat", json={
                    "tool_count": len(manifest.all_tools()),
                })
        except Exception:
            pass
        await asyncio.sleep(30)
```

Start it before `server.serve()`:
```python
if pi_alive:
    asyncio.create_task(_heartbeat_loop(pi_url, manifest))
```

**Commit**
```bash
git add main.py
git commit -m "feat(boot): add Pi heartbeat background task"
```

---

### Task 12: Pi Snapshot After Successful Forge

**Files:**
- Modify: `jaraxxus/forge/persister.py`

After successful persist, send a snapshot to the Pi:

```python
# At end of persist_tool, after registry.register:
try:
    import httpx
    async with httpx.AsyncClient(timeout=5.0) as client:
        await client.post(
            f"http://192.168.1.27:8082/snapshot",
            json={"manifest": manifest.all_tools()},
        )
except Exception:
    pass  # Pi offline is non-fatal
```

**Commit**
```bash
git add jaraxxus/forge/persister.py
git commit -m "feat(forge): send manifest snapshot to Pi after successful forge"
```

---

### Task 13: Alexandria Integration into Forge Spec Phase

**Files:**
- Modify: `jaraxxus/agent/nodes.py` (forge_node)

Update `forge_node` to query Alexandria and Codex before generating the spec. If Alexandria misses, use `docs_fetcher` to pull docs and cache them.

This integrates the research substep into the forge pipeline:

```python
# Before spec generation in forge_node:
# Query Alexandria for reference docs
from jaraxxus.memory.alexandria import AlexandriaStore
from jaraxxus.tools.docs_fetcher import fetch_docs

if self._alexandria is not None:
    docs = await self._alexandria.query(tool_name, top_k=2)
    if docs:
        reference_docs = "\n".join(d["content"][:1000] for d in docs)
    else:
        # Attempt to fetch docs (heuristic URL construction)
        # ... fetch and cache ...
```

**Commit**
```bash
git add jaraxxus/agent/nodes.py
git commit -m "feat(forge): integrate Alexandria docs lookup into spec phase"
```

---

### Task 14: Phase 4 Smoke Tests

**Files:**
- Create: `tests/test_phase4_smoke.py`

```python
"""Phase 4 smoke tests — verify Forge pipeline end-to-end."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from jaraxxus.forge.spec import ToolSpec, FunctionSpec, validate_spec
from jaraxxus.forge.manifest import Manifest
from jaraxxus.tools.registry import CapabilityRegistry


def test_forge_spec_roundtrip():
    spec = ToolSpec(
        name="test", description="test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "str"}, returns="str")],
        dependencies=["httpx"],
    )
    d = spec.to_dict()
    spec2 = ToolSpec.from_dict(d)
    assert spec2.name == spec.name
    assert spec2.functions[0].name == "f"
    assert spec2.dependencies == ["httpx"]


def test_manifest_survives_restart(tmp_path):
    path = tmp_path / "manifest.json"
    m = Manifest(path=path)
    m.add_tool(name="forged_tool", tool_type="forged",
               path="mcp_servers/forged_tool/server.py",
               functions=["do_thing"], description="test")
    m2 = Manifest(path=path)
    assert m2.get("forged_tool") is not None
    assert m2.get("filesystem") is not None  # builtins preserved


@pytest.mark.asyncio
async def test_validator_catches_bad_code():
    from jaraxxus.forge.validator import validate_tool_code
    result = await validate_tool_code("import sys; sys.exit(1)")
    assert result["valid"] is False


@pytest.mark.asyncio
async def test_alexandria_roundtrip(tmp_path):
    from jaraxxus.memory.alexandria import AlexandriaStore
    store = AlexandriaStore(path=str(tmp_path / "alex"))
    await store.store_doc("test", "1.0", "API", "GET /api/v2/robot/state returns JSON")
    results = await store.query("robot state", top_k=1)
    assert len(results) == 1
    assert "robot" in results[0]["content"]
    store.close()


def test_delegate_routes_to_forge_for_unknown_tool():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(llm=MagicMock(), tools={}, config=Config())
    state = {
        "current_plan": [{"step": 1, "tool": "totally_new_tool", "args": {}}],
        "active_step_index": 0,
        "messages": [],
    }
    assert factory.delegate_node(state) == "forge"
```

**Commit**
```bash
git add tests/test_phase4_smoke.py
git commit -m "test(phase4): add smoke tests for Forge pipeline"
```

---

### Task 15: Full Suite Verification

**Step 1: Run complete test suite**
```bash
pytest tests/ -v --tb=short 2>&1 | tail -30
pytest tests/ -q | grep "passed"
```
Expected: 200+ tests, all PASS

**Step 2: Verify file structure**
```bash
find jaraxxus/forge -type f -name '*.py' | sort
find jaraxxus/memory/alexandria.py jaraxxus/tools/docs_fetcher.py -type f
```

**Step 3: Commit any final fixes**

---

## Task Dependency Order

```
Task 1: ToolSpec (standalone)
Task 2: Manifest (standalone)
Task 3: Alexandria (standalone)
Task 4: Docs fetcher (standalone)
Task 5: Builder (depends on Task 1)
Task 6: Validator (standalone, uses existing sandbox)
Task 7: Persister (depends on Tasks 1, 2)
Task 8: Graph integration (depends on Tasks 1, 5, 6, 7)
Task 9: Pi recovery (standalone, extends pi_server)
Task 10: Boot wiring (depends on Tasks 2, 9)
Task 11: Heartbeat (depends on Task 10)
Task 12: Pi snapshot (depends on Tasks 7, 9)
Task 13: Alexandria into forge (depends on Tasks 3, 4, 8)
Task 14: Smoke tests (depends on all)
Task 15: Full verification (depends on all)
```

Tasks 1-4 can be built independently. Tasks 5-7 build on Task 1. Task 8 is the big integration. Tasks 9-12 are the Pi recovery arc. Task 13 wires Alexandria into the forge. Tasks 14-15 are verification.

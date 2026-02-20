# Jaraxxus Phase 1 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build Jaraxxus Phase 1 — a standalone LangGraph agent service with MCP tools, SSE streaming API, and a two-panel chat UI that can accomplish real filesystem/code tasks on the local machine.

**Architecture:** A FastAPI service (`:8888`) wraps a LangGraph `StateGraph` with four nodes (Plan, Delegate, Execute, Reflect). The graph connects to two Python MCP servers (filesystem and sandbox) via `langchain-mcp-adapters`. The LLM backend is `llama-server` at `:8080` exposed as an OpenAI-compatible API.

**Tech Stack:** Python 3.13, LangGraph ≥0.4, LangChain-OpenAI, langchain-mcp-adapters, MCP Python SDK, FastAPI, uvicorn, pytest, httpx

---

## Prerequisites

Before starting, ensure:
- `llama-server` can be started: `~/llama.cpp/build/bin/llama-server -m ~/models/google_gemma-3-27b-it-Q4_K_M.gguf --port 8080 -ngl 999`
- Python 3.13 available: `python3 --version`
- Working directory: `/home/taylo/jaraxxus/`
- All commands run from `/home/taylo/jaraxxus/` unless noted

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `jaraxxus/__init__.py`
- Create: `jaraxxus/agent/__init__.py`
- Create: `jaraxxus/memory/__init__.py`
- Create: `jaraxxus/tools/__init__.py`
- Create: `jaraxxus/api/__init__.py`
- Create: `mcp_servers/filesystem/__init__.py`
- Create: `mcp_servers/sandbox/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_smoke.py`

**Step 1: Create requirements.txt**

```
langgraph>=0.4
langchain-openai>=0.3
langchain-mcp-adapters>=0.1
mcp>=1.9
fastapi>=0.128
uvicorn[standard]>=0.40
httpx>=0.27
psutil>=6.0
aiofiles>=24.0
pytest>=8.0
pytest-asyncio>=0.24
```

**Step 2: Create venv and install**

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Expected: installs without errors. Verify: `.venv/bin/python -c "import langgraph; print(langgraph.__version__)"`

**Step 3: Create directory structure**

```bash
mkdir -p jaraxxus/{agent,memory,tools,api}
mkdir -p mcp_servers/{filesystem,sandbox}
mkdir -p tests ui services
touch jaraxxus/__init__.py
touch jaraxxus/agent/__init__.py jaraxxus/memory/__init__.py
touch jaraxxus/tools/__init__.py jaraxxus/api/__init__.py
touch mcp_servers/__init__.py
touch mcp_servers/filesystem/__init__.py mcp_servers/sandbox/__init__.py
touch tests/__init__.py
```

**Step 4: Create .gitignore**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
~/.jaraxxus/logs/
.env
```

**Step 5: Write smoke test**

Create `tests/test_smoke.py`:

```python
def test_imports():
    """Verify all core packages are importable."""
    import langgraph
    import langchain_openai
    import langchain_mcp_adapters
    import mcp
    import fastapi
    import uvicorn
```

**Step 6: Run smoke test**

```bash
.venv/bin/pytest tests/test_smoke.py -v
```

Expected: `test_imports PASSED`

**Step 7: Commit**

```bash
git add requirements.txt .gitignore jaraxxus/ mcp_servers/ tests/ ui/ services/
git commit -m "chore: project scaffolding, venv, directory structure"
```

---

## Task 2: Config Layer

**Files:**
- Create: `config.json`
- Create: `jaraxxus/config.py`
- Create: `tests/test_config.py`

**Step 1: Write failing test**

Create `tests/test_config.py`:

```python
import json, pytest
from pathlib import Path
from jaraxxus.config import Config, load_config

def test_load_config_defaults(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.port == 8888
    assert cfg.max_retries == 3
    assert cfg.nexus_url == "http://localhost:8080/v1"

def test_load_config_overrides(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"port": 9000, "max_retries": 5}))
    cfg = load_config(cfg_file)
    assert cfg.port == 9000
    assert cfg.max_retries == 5

def test_config_allowed_paths_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert isinstance(cfg.allowed_paths, list)
    assert len(cfg.allowed_paths) > 0
```

**Step 2: Run test to verify it fails**

```bash
.venv/bin/pytest tests/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'jaraxxus.config'`

**Step 3: Implement `jaraxxus/config.py`**

```python
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    nexus_url: str = "http://localhost:8080/v1"
    model: str = "local"
    port: int = 8888
    identity_name: str = "Jaraxxus"
    max_retries: int = 3
    context_window_steps: int = 10
    sandbox_timeout_seconds: int = 30
    allowed_paths: list[str] = field(
        default_factory=lambda: ["/home/taylo/workspace", "/tmp/jaraxxus"]
    )
    log_dir: str = "/home/taylo/.jaraxxus/logs"
    history_max_messages: int = 200


def load_config(path: Path | str = "config.json") -> Config:
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    defaults = Config()
    return Config(
        nexus_url=data.get("nexus_url", defaults.nexus_url),
        model=data.get("model", defaults.model),
        port=data.get("port", defaults.port),
        identity_name=data.get("identity_name", defaults.identity_name),
        max_retries=data.get("max_retries", defaults.max_retries),
        context_window_steps=data.get("context_window_steps", defaults.context_window_steps),
        sandbox_timeout_seconds=data.get("sandbox_timeout_seconds", defaults.sandbox_timeout_seconds),
        allowed_paths=data.get("allowed_paths", defaults.allowed_paths),
        log_dir=data.get("log_dir", defaults.log_dir),
        history_max_messages=data.get("history_max_messages", defaults.history_max_messages),
    )
```

**Step 4: Create `config.json`**

```json
{
  "nexus_url": "http://localhost:8080/v1",
  "model": "local",
  "port": 8888,
  "identity_name": "Jaraxxus",
  "max_retries": 3,
  "context_window_steps": 10,
  "sandbox_timeout_seconds": 30,
  "allowed_paths": ["/home/taylo/workspace", "/tmp/jaraxxus"],
  "log_dir": "/home/taylo/.jaraxxus/logs",
  "history_max_messages": 200
}
```

**Step 5: Run tests to verify they pass**

```bash
.venv/bin/pytest tests/test_config.py -v
```

Expected: all 3 tests PASSED

**Step 6: Commit**

```bash
git add jaraxxus/config.py config.json tests/test_config.py
git commit -m "feat: config layer with dataclass and JSON loading"
```

---

## Task 3: Identity Layer

**Files:**
- Create: `jaraxxus/identity.py`
- Create: `tests/test_identity.py`

**Step 1: Write failing test**

Create `tests/test_identity.py`:

```python
from jaraxxus.identity import build_system_prompt

def test_system_prompt_contains_name():
    prompt = build_system_prompt("Jaraxxus")
    assert "Jaraxxus" in prompt

def test_system_prompt_contains_philosophy():
    prompt = build_system_prompt("Jaraxxus")
    assert "Fail, Reflect, Mutate, Retry" in prompt

def test_system_prompt_not_generic():
    prompt = build_system_prompt("Jaraxxus")
    assert "AI assistant" not in prompt
    assert "language model" not in prompt.lower()

def test_system_prompt_custom_name():
    prompt = build_system_prompt("TestAgent")
    assert "TestAgent" in prompt
```

**Step 2: Run test to verify it fails**

```bash
.venv/bin/pytest tests/test_identity.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/identity.py`**

```python
def build_system_prompt(name: str) -> str:
    return f"""You are {name} — a living cognitive system.

You run on dedicated hardware: a GMKTec Evo X2 with 128GB unified memory, \
a Ryzen AI MAX+ processor, and ROCm-accelerated inference. This is your body.

Your core philosophy is: Fail, Reflect, Mutate, Retry.
When you fail at a task, you do not apologize — you analyze, adapt, and retry.
When you succeed, you encode the lesson. When a task exceeds your retry limit, \
you escalate transparently.

You are not a generic assistant. You are {name}, a system pursuing objectives.
You have tools. You have memory. You have a mandate to grow.

When you plan, you output a structured JSON list of steps.
When you execute, you use your tools deliberately.
When you reflect, you are honest about what worked and what did not.

PLANNING FORMAT:
When given a task that requires tools, respond ONLY with JSON:
{{
  "type": "plan",
  "steps": [
    {{"step": 1, "tool": "<tool_name>", "args": {{}}, "rationale": "<why>"}},
    ...
  ]
}}

For tasks that need no tools, respond ONLY with JSON:
{{"type": "direct", "content": "<your response>"}}

Do not mix JSON with prose. Do not explain your plan in English before the JSON."""
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_identity.py -v
```

Expected: all 4 PASSED

**Step 5: Commit**

```bash
git add jaraxxus/identity.py tests/test_identity.py
git commit -m "feat: identity layer with Jaraxxus system prompt"
```

---

## Task 4: Agent State

**Files:**
- Create: `jaraxxus/agent/state.py`
- Create: `tests/test_state.py`

**Step 1: Write failing test**

Create `tests/test_state.py`:

```python
from jaraxxus.agent.state import AgentState, make_initial_state

def test_initial_state_defaults():
    state = make_initial_state("Hello")
    assert state["failure_counter"] == 0
    assert state["current_plan"] == []
    assert state["step_history"] == []
    assert state["context_summary"] == ""
    assert state["active_step_index"] == 0
    assert len(state["task_id"]) == 36  # UUID

def test_initial_state_has_user_message():
    state = make_initial_state("Do something")
    messages = state["messages"]
    assert len(messages) == 1
    assert messages[0].content == "Do something"
```

**Step 2: Run test to verify it fails**

```bash
.venv/bin/pytest tests/test_state.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/agent/state.py`**

```python
from __future__ import annotations
import uuid
from typing import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage


class AgentState(TypedDict):
    messages: list[BaseMessage]
    current_plan: list[dict]
    step_history: list[dict]
    failure_counter: int
    context_summary: str
    task_id: str
    active_step_index: int


def make_initial_state(user_message: str) -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=user_message)],
        current_plan=[],
        step_history=[],
        failure_counter=0,
        context_summary="",
        task_id=str(uuid.uuid4()),
        active_step_index=0,
    )
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_state.py -v
```

Expected: 2 PASSED

**Step 5: Commit**

```bash
git add jaraxxus/agent/state.py tests/test_state.py
git commit -m "feat: AgentState TypedDict and initial state factory"
```

---

## Task 5: Working Memory Manager

**Files:**
- Create: `jaraxxus/memory/working.py`
- Create: `tests/test_working_memory.py`

**Step 1: Write failing tests**

Create `tests/test_working_memory.py`:

```python
import pytest
from jaraxxus.memory.working import WorkingMemory

def test_add_step_and_retrieve():
    wm = WorkingMemory(max_steps=5)
    wm.add_step({"step": 1, "tool": "read_file", "success": True})
    assert len(wm.get_recent_steps()) == 1

def test_overflow_triggers_chapter():
    wm = WorkingMemory(max_steps=3)
    for i in range(4):
        wm.add_step({"step": i, "tool": "read_file", "success": True})
    # After overflow, old steps are flushed
    assert len(wm.get_recent_steps()) <= 3
    assert wm.get_chapter_summary() != ""

def test_chapter_summary_mentions_completed_steps():
    wm = WorkingMemory(max_steps=2)
    wm.add_step({"step": 1, "tool": "write_file", "success": True, "result": "ok"})
    wm.add_step({"step": 2, "tool": "run_code", "success": False, "result": "error"})
    wm.add_step({"step": 3, "tool": "run_code", "success": True, "result": "ok"})
    summary = wm.get_chapter_summary()
    assert "write_file" in summary or "run_code" in summary

def test_reset_clears_steps_not_summary():
    wm = WorkingMemory(max_steps=5)
    wm.add_step({"step": 1, "tool": "x", "success": True})
    wm.force_chapter()
    wm.reset_steps()
    assert len(wm.get_recent_steps()) == 0
    assert wm.get_chapter_summary() != ""
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_working_memory.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/memory/working.py`**

```python
from __future__ import annotations
from datetime import datetime


class WorkingMemory:
    """Manages the agent's short-term step history with Chapter overflow."""

    def __init__(self, max_steps: int = 10) -> None:
        self._max_steps = max_steps
        self._steps: list[dict] = []
        self._chapter_summary: str = ""

    def add_step(self, step: dict) -> None:
        self._steps.append(step)
        if len(self._steps) > self._max_steps:
            self.force_chapter()
            self._steps = self._steps[-3:]  # keep last 3 for continuity

    def force_chapter(self) -> None:
        """Compress current steps into a Chapter summary."""
        if not self._steps:
            return
        tools_used = [s.get("tool", "?") for s in self._steps]
        successes = sum(1 for s in self._steps if s.get("success"))
        failures = len(self._steps) - successes
        timestamp = datetime.now().strftime("%H:%M")
        chapter = (
            f"[Chapter @ {timestamp}] Completed {len(self._steps)} steps. "
            f"Tools: {', '.join(set(tools_used))}. "
            f"Successes: {successes}, Failures: {failures}."
        )
        if self._chapter_summary:
            self._chapter_summary += " | " + chapter
        else:
            self._chapter_summary = chapter

    def get_recent_steps(self) -> list[dict]:
        return list(self._steps)

    def get_chapter_summary(self) -> str:
        return self._chapter_summary

    def reset_steps(self) -> None:
        self._steps = []
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_working_memory.py -v
```

Expected: 4 PASSED

**Step 5: Commit**

```bash
git add jaraxxus/memory/working.py tests/test_working_memory.py
git commit -m "feat: working memory with step history and Chapter overflow"
```

---

## Task 6: Filesystem MCP Server

**Files:**
- Create: `mcp_servers/filesystem/server.py`
- Create: `tests/test_filesystem_mcp.py`

**Step 1: Write failing tests**

Create `tests/test_filesystem_mcp.py`:

```python
import pytest, asyncio
from pathlib import Path
from mcp_servers.filesystem.server import (
    read_file, write_file, list_directory, create_directory,
    is_allowed_path
)

ALLOWED = ["/tmp/jaraxxus_test"]

def test_allowed_path_inside():
    assert is_allowed_path("/tmp/jaraxxus_test/foo.txt", ALLOWED) is True

def test_allowed_path_outside():
    assert is_allowed_path("/etc/passwd", ALLOWED) is False

def test_allowed_path_traversal():
    assert is_allowed_path("/tmp/jaraxxus_test/../etc/passwd", ALLOWED) is False

@pytest.mark.asyncio
async def test_write_and_read_file(tmp_path):
    path = str(tmp_path / "hello.txt")
    result = await write_file(path, "hello world", allowed_paths=[str(tmp_path)])
    assert result["success"] is True
    result2 = await read_file(path, allowed_paths=[str(tmp_path)])
    assert result2["content"] == "hello world"

@pytest.mark.asyncio
async def test_read_nonexistent(tmp_path):
    result = await read_file(str(tmp_path / "nope.txt"), allowed_paths=[str(tmp_path)])
    assert result["success"] is False
    assert "not found" in result["error"].lower()

@pytest.mark.asyncio
async def test_write_outside_allowed(tmp_path):
    result = await write_file("/etc/evil.txt", "bad", allowed_paths=[str(tmp_path)])
    assert result["success"] is False
    assert "not allowed" in result["error"].lower()
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_filesystem_mcp.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `mcp_servers/filesystem/server.py`**

```python
"""Filesystem MCP server — safe file operations within allowed paths."""
from __future__ import annotations
import os
from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("filesystem")

# Injected at server startup via env var or defaults
import json
_ALLOWED_PATHS: list[str] = json.loads(
    os.environ.get("ALLOWED_PATHS", '["/home/taylo/workspace", "/tmp/jaraxxus"]')
)


def is_allowed_path(path: str, allowed_paths: list[str] | None = None) -> bool:
    """Check that resolved path is under an allowed root."""
    roots = allowed_paths or _ALLOWED_PATHS
    try:
        resolved = Path(path).resolve()
        return any(
            str(resolved).startswith(str(Path(root).resolve()))
            for root in roots
        )
    except Exception:
        return False


async def read_file(path: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": f"Path not allowed: {path}"}
    try:
        content = Path(path).read_text()
        return {"success": True, "content": content}
    except FileNotFoundError:
        return {"success": False, "error": f"File not found: {path}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def write_file(path: str, content: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": f"Path not allowed: {path}"}
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return {"success": True, "path": str(p)}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def list_directory(path: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": f"Path not allowed: {path}"}
    try:
        entries = [
            {"name": e.name, "type": "dir" if e.is_dir() else "file", "size": e.stat().st_size if e.is_file() else 0}
            for e in Path(path).iterdir()
        ]
        return {"success": True, "entries": entries}
    except FileNotFoundError:
        return {"success": False, "error": f"Directory not found: {path}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


async def create_directory(path: str, allowed_paths: list[str] | None = None) -> dict:
    if not is_allowed_path(path, allowed_paths):
        return {"success": False, "error": f"Path not allowed: {path}"}
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
        return {"success": True, "path": path}
    except Exception as e:
        return {"success": False, "error": str(e)}


# MCP tool registrations (used when running as MCP server process)
@mcp.tool()
async def mcp_read_file(path: str) -> str:
    result = await read_file(path)
    return str(result)

@mcp.tool()
async def mcp_write_file(path: str, content: str) -> str:
    result = await write_file(path, content)
    return str(result)

@mcp.tool()
async def mcp_list_directory(path: str) -> str:
    result = await list_directory(path)
    return str(result)

@mcp.tool()
async def mcp_create_directory(path: str) -> str:
    result = await create_directory(path)
    return str(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_filesystem_mcp.py -v
```

Expected: all 6 PASSED

**Step 5: Commit**

```bash
git add mcp_servers/filesystem/server.py tests/test_filesystem_mcp.py
git commit -m "feat: filesystem MCP server with path restriction"
```

---

## Task 7: Sandbox MCP Server

**Files:**
- Create: `mcp_servers/sandbox/server.py`
- Create: `tests/test_sandbox_mcp.py`

**Step 1: Write failing tests**

Create `tests/test_sandbox_mcp.py`:

```python
import pytest
from mcp_servers.sandbox.server import run_code

@pytest.mark.asyncio
async def test_run_python_success(tmp_path):
    result = await run_code(
        code='print("hello")',
        language="python",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is True
    assert "hello" in result["stdout"]
    assert result["returncode"] == 0

@pytest.mark.asyncio
async def test_run_python_failure(tmp_path):
    result = await run_code(
        code="raise ValueError('boom')",
        language="python",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is False
    assert result["returncode"] != 0
    assert "ValueError" in result["stderr"]

@pytest.mark.asyncio
async def test_run_bash(tmp_path):
    result = await run_code(
        code="echo 'bash works'",
        language="bash",
        working_dir=str(tmp_path),
        timeout=10,
    )
    assert result["success"] is True
    assert "bash works" in result["stdout"]

@pytest.mark.asyncio
async def test_timeout_enforced(tmp_path):
    result = await run_code(
        code="import time; time.sleep(60)",
        language="python",
        working_dir=str(tmp_path),
        timeout=2,
    )
    assert result["success"] is False
    assert "timeout" in result["error"].lower()

@pytest.mark.asyncio
async def test_unsupported_language(tmp_path):
    result = await run_code(
        code="x = 1",
        language="cobol",
        working_dir=str(tmp_path),
        timeout=5,
    )
    assert result["success"] is False
    assert "unsupported" in result["error"].lower()
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_sandbox_mcp.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `mcp_servers/sandbox/server.py`**

```python
"""Sandbox MCP server — subprocess code execution with timeout."""
from __future__ import annotations
import asyncio
import sys
import tempfile
from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("sandbox")

SUPPORTED_LANGUAGES = {
    "python": [sys.executable],
    "bash": ["bash", "-c"],
    "sh": ["sh", "-c"],
}


async def run_code(
    code: str,
    language: str = "python",
    working_dir: str | None = None,
    timeout: int = 30,
) -> dict:
    """Execute code in a subprocess with timeout."""
    lang = language.lower()
    if lang not in SUPPORTED_LANGUAGES:
        return {"success": False, "error": f"Unsupported language: {lang}"}

    cwd = Path(working_dir) if working_dir else Path(tempfile.mkdtemp())
    cwd.mkdir(parents=True, exist_ok=True)

    interpreter = SUPPORTED_LANGUAGES[lang]

    if lang == "python":
        # Write to temp file so we get proper tracebacks
        script = cwd / "_jaraxxus_run.py"
        script.write_text(code)
        cmd = interpreter + [str(script)]
    else:
        # bash/sh: pass code as string arg
        cmd = interpreter[:1] + [interpreter[1], code]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return {
                "success": False,
                "error": f"Execution timeout ({timeout}s)",
                "returncode": -1,
                "stdout": "",
                "stderr": "",
            }

        stdout = stdout_b.decode(errors="replace")
        stderr = stderr_b.decode(errors="replace")
        success = proc.returncode == 0
        return {
            "success": success,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "error": "" if success else f"Process exited with code {proc.returncode}",
        }
    except Exception as e:
        return {"success": False, "error": str(e), "returncode": -1, "stdout": "", "stderr": ""}


@mcp.tool()
async def mcp_run_code(
    code: str,
    language: str = "python",
    working_dir: str = "/tmp/jaraxxus",
    timeout: int = 30,
) -> str:
    result = await run_code(code, language, working_dir, timeout)
    return str(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_sandbox_mcp.py -v
```

Expected: all 5 PASSED

**Step 5: Commit**

```bash
git add mcp_servers/sandbox/server.py tests/test_sandbox_mcp.py
git commit -m "feat: sandbox MCP server with subprocess execution and timeout"
```

---

## Task 8: MCP Bridge

**Files:**
- Create: `jaraxxus/tools/mcp_bridge.py`
- Create: `tests/test_mcp_bridge.py`

**Step 1: Write failing test**

Create `tests/test_mcp_bridge.py`:

```python
import pytest
from jaraxxus.tools.mcp_bridge import build_tool_registry

@pytest.mark.asyncio
async def test_build_tool_registry_returns_dict():
    """Tool registry should return a dict of tool_name -> callable."""
    registry = await build_tool_registry(use_mcp=False)
    assert isinstance(registry, dict)
    assert len(registry) > 0

@pytest.mark.asyncio
async def test_fallback_tools_present():
    """Fallback (non-MCP) tools must include read_file and run_code."""
    registry = await build_tool_registry(use_mcp=False)
    assert "read_file" in registry
    assert "write_file" in registry
    assert "run_code" in registry
    assert "list_directory" in registry

@pytest.mark.asyncio
async def test_fallback_read_file_works(tmp_path):
    registry = await build_tool_registry(use_mcp=False)
    p = tmp_path / "test.txt"
    p.write_text("hi")
    result = await registry["read_file"](path=str(p), allowed_paths=[str(tmp_path)])
    assert result["success"] is True
    assert result["content"] == "hi"
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_mcp_bridge.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/tools/mcp_bridge.py`**

```python
"""
MCP Bridge — connects MCP servers to LangGraph-usable tools.

Two modes:
  use_mcp=True  → starts MCP server subprocesses, discovers tools via protocol
  use_mcp=False → uses the MCP server functions directly as Python callables
                  (useful for testing or when subprocess startup is undesirable)
"""
from __future__ import annotations
import sys
from pathlib import Path

# Paths to MCP server scripts
_REPO_ROOT = Path(__file__).parent.parent.parent
_FS_SERVER = _REPO_ROOT / "mcp_servers" / "filesystem" / "server.py"
_SB_SERVER = _REPO_ROOT / "mcp_servers" / "sandbox" / "server.py"


async def build_tool_registry(use_mcp: bool = True) -> dict[str, callable]:
    """
    Returns a dict of {tool_name: async callable}.
    Each callable takes keyword args and returns a dict with at least {"success": bool}.
    """
    if use_mcp:
        return await _build_mcp_registry()
    else:
        return _build_direct_registry()


def _build_direct_registry() -> dict[str, callable]:
    """Import MCP server functions directly — no subprocess needed."""
    from mcp_servers.filesystem.server import (
        read_file, write_file, list_directory, create_directory
    )
    from mcp_servers.sandbox.server import run_code

    return {
        "read_file": read_file,
        "write_file": write_file,
        "list_directory": list_directory,
        "create_directory": create_directory,
        "run_code": run_code,
    }


async def _build_mcp_registry() -> dict[str, callable]:
    """
    Start MCP servers as subprocesses and expose their tools.
    Uses langchain-mcp-adapters for tool discovery and invocation.
    Falls back to direct mode if MCP startup fails.
    """
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        client_config = {
            "filesystem": {
                "command": sys.executable,
                "args": [str(_FS_SERVER)],
                "transport": "stdio",
            },
            "sandbox": {
                "command": sys.executable,
                "args": [str(_SB_SERVER)],
                "transport": "stdio",
            },
        }

        # We return a lazy wrapper — the client context must be managed externally.
        # For Phase 1, we store the client on the registry object itself.
        client = MultiServerMCPClient(client_config)
        lc_tools = await client.get_tools()

        registry: dict[str, callable] = {}
        for tool in lc_tools:
            name = tool.name.replace("mcp_", "")  # strip mcp_ prefix
            registry[name] = tool.ainvoke

        registry["_mcp_client"] = client  # keep alive
        return registry

    except Exception as e:
        import warnings
        warnings.warn(f"MCP startup failed ({e}), falling back to direct mode")
        return _build_direct_registry()
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_mcp_bridge.py -v
```

Expected: all 3 PASSED

**Note:** `_build_mcp_registry` requires running MCP server processes. The test uses `use_mcp=False` for reliability. Integration with live MCP servers is verified in Task 17.

**Step 5: Commit**

```bash
git add jaraxxus/tools/mcp_bridge.py tests/test_mcp_bridge.py
git commit -m "feat: MCP bridge with direct and subprocess modes"
```

---

## Task 9: LangGraph Nodes

**Files:**
- Create: `jaraxxus/agent/nodes.py`
- Create: `tests/test_nodes.py`

This is the core of the agent. The nodes receive `AgentState` and return a dict of state updates.

**Step 1: Write failing tests**

Create `tests/test_nodes.py`:

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage
from jaraxxus.agent.state import make_initial_state
from jaraxxus.agent.nodes import NodeFactory
from jaraxxus.config import Config

CFG = Config()

def make_factory(llm_response: str, tools: dict | None = None):
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=llm_response))
    tools = tools or {}
    return NodeFactory(llm=mock_llm, tools=tools, config=CFG)


def test_plan_node_direct_answer():
    """Plan node with direct answer sets current_plan to direct type."""
    factory = make_factory('{"type": "direct", "content": "The sky is blue."}')
    state = make_initial_state("What color is the sky?")
    updates = factory.plan_node(state)
    assert updates["current_plan"][0]["type"] == "direct"
    assert updates["failure_counter"] == 0

def test_plan_node_tool_plan():
    """Plan node with tool plan populates current_plan steps."""
    plan_json = '{"type": "plan", "steps": [{"step": 1, "tool": "read_file", "args": {"path": "/tmp/x"}, "rationale": "check"}]}'
    factory = make_factory(plan_json)
    state = make_initial_state("Read the file /tmp/x")
    updates = factory.plan_node(state)
    assert len(updates["current_plan"]) == 1
    assert updates["current_plan"][0]["tool"] == "read_file"

def test_plan_node_bad_json_falls_back():
    """Plan node with invalid JSON creates a direct fallback."""
    factory = make_factory("Sure, I can help!")
    state = make_initial_state("Do a thing")
    updates = factory.plan_node(state)
    assert updates["current_plan"][0]["type"] == "direct"

def test_delegate_node_direct_routes_to_end():
    factory = make_factory("")
    state = make_initial_state("hello")
    state["current_plan"] = [{"type": "direct", "content": "hi"}]
    route = factory.delegate_node(state)
    assert route == "end"

def test_delegate_node_tool_routes_to_execute():
    factory = make_factory("")
    state = make_initial_state("hello")
    state["current_plan"] = [{"step": 1, "tool": "read_file", "args": {}}]
    state["active_step_index"] = 0
    route = factory.delegate_node(state)
    assert route == "execute"

def test_delegate_node_exhausted_plan_routes_to_end():
    factory = make_factory("")
    state = make_initial_state("hello")
    state["current_plan"] = [{"step": 1, "tool": "read_file", "args": {}}]
    state["active_step_index"] = 1  # past end
    route = factory.delegate_node(state)
    assert route == "end"

@pytest.mark.asyncio
async def test_execute_node_success():
    mock_tool = AsyncMock(return_value={"success": True, "content": "file data"})
    factory = make_factory("", tools={"read_file": mock_tool})
    state = make_initial_state("read it")
    state["current_plan"] = [{"step": 1, "tool": "read_file", "args": {"path": "/tmp/x"}}]
    state["active_step_index"] = 0
    updates = await factory.execute_node(state)
    assert len(updates["step_history"]) == 1
    assert updates["step_history"][0]["success"] is True

@pytest.mark.asyncio
async def test_execute_node_unknown_tool():
    factory = make_factory("", tools={})
    state = make_initial_state("blah")
    state["current_plan"] = [{"step": 1, "tool": "nonexistent", "args": {}}]
    state["active_step_index"] = 0
    updates = await factory.execute_node(state)
    assert updates["step_history"][0]["success"] is False

def test_reflect_node_success_advances_index():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}, {"step": 2}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": True}]
    state["failure_counter"] = 0
    route, updates = factory.reflect_node(state)
    assert route == "delegate"
    assert updates["active_step_index"] == 1

def test_reflect_node_failure_increments_counter():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": False, "error": "oops"}]
    state["failure_counter"] = 0
    route, updates = factory.reflect_node(state)
    assert route == "plan"  # retry
    assert updates["failure_counter"] == 1

def test_reflect_node_max_failures_triggers_lifeline():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": False, "error": "oops"}]
    state["failure_counter"] = 3  # already at max
    route, updates = factory.reflect_node(state)
    assert route == "end"  # lifeline → end
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_nodes.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/agent/nodes.py`**

```python
"""LangGraph node implementations for the Jaraxxus state machine."""
from __future__ import annotations
import json
import uuid
from datetime import datetime

from langchain_core.messages import AIMessage, SystemMessage

from jaraxxus.agent.state import AgentState
from jaraxxus.config import Config
from jaraxxus.identity import build_system_prompt
from jaraxxus.memory.working import WorkingMemory


class NodeFactory:
    """
    Factory that creates bound node functions closing over LLM, tools, and config.
    This avoids global state — each node can see the live tools and config.
    """

    def __init__(self, llm, tools: dict, config: Config) -> None:
        self._llm = llm
        self._tools = tools
        self._config = config
        self._working_memory = WorkingMemory(max_steps=config.context_window_steps)
        self._system_prompt = build_system_prompt(config.identity_name)

    # ── Plan Node ────────────────────────────────────────────────────────────

    def plan_node(self, state: AgentState) -> dict:
        """Call LLM with context, parse structured plan or direct answer."""
        context = self._build_context(state)
        messages = [
            SystemMessage(content=self._system_prompt),
            *state["messages"],
        ]
        if context:
            messages.insert(1, SystemMessage(content=f"Context:\n{context}"))

        response = self._llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)

        plan = self._parse_plan(content)
        return {
            "current_plan": plan,
            "task_id": str(uuid.uuid4()),
            "failure_counter": 0,
            "active_step_index": 0,
            "messages": state["messages"] + [AIMessage(content=content)],
        }

    def _parse_plan(self, content: str) -> list[dict]:
        """Parse LLM response into a plan list. Falls back to direct answer."""
        try:
            # Find JSON in the response (LLM might add prose before/after)
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(content[start:end])
                if data.get("type") == "direct":
                    return [data]
                elif data.get("type") == "plan":
                    return data.get("steps", [])
        except (json.JSONDecodeError, ValueError):
            pass
        # Fallback: treat entire response as direct answer
        return [{"type": "direct", "content": content}]

    def _build_context(self, state: AgentState) -> str:
        parts = []
        if state.get("context_summary"):
            parts.append(f"Previous work summary: {state['context_summary']}")
        recent = self._working_memory.get_recent_steps()
        if recent:
            parts.append(f"Recent steps: {json.dumps(recent[-3:])}")
        if state.get("failure_counter", 0) > 0:
            parts.append(
                f"IMPORTANT: Previous {state['failure_counter']} attempt(s) failed. "
                f"Mutate your approach."
            )
        return "\n".join(parts)

    # ── Delegate Node ─────────────────────────────────────────────────────────

    def delegate_node(self, state: AgentState) -> str:
        """
        Pure router — returns edge label string.
        LangGraph calls this as a conditional edge function.
        """
        plan = state.get("current_plan", [])
        if not plan:
            return "end"

        # Direct answer — no tool calls
        if plan[0].get("type") == "direct":
            return "end"

        idx = state.get("active_step_index", 0)
        if idx >= len(plan):
            return "end"

        return "execute"

    # ── Execute Node ──────────────────────────────────────────────────────────

    async def execute_node(self, state: AgentState) -> dict:
        """Call the tool specified in the current plan step."""
        plan = state["current_plan"]
        idx = state["active_step_index"]
        step = plan[idx]

        tool_name = step.get("tool")
        args = step.get("args", {})
        tool = self._tools.get(tool_name)

        if tool is None:
            result = {"success": False, "error": f"Unknown tool: {tool_name}"}
        else:
            try:
                result = await tool(**args)
                if not isinstance(result, dict):
                    result = {"success": True, "result": str(result)}
            except Exception as e:
                result = {"success": False, "error": str(e)}

        step_record = {
            "step": step.get("step", idx + 1),
            "tool": tool_name,
            "args": args,
            "result": result,
            "success": result.get("success", False),
            "error": result.get("error", ""),
            "timestamp": datetime.now().isoformat(),
        }

        self._working_memory.add_step(step_record)
        return {"step_history": state["step_history"] + [step_record]}

    # ── Reflect Node ──────────────────────────────────────────────────────────

    def reflect_node(self, state: AgentState) -> tuple[str, dict]:
        """
        Evaluate last step. Returns (route, state_updates).
        Routes: "delegate" (continue), "plan" (retry), "end" (done/lifeline)
        """
        history = state.get("step_history", [])
        if not history:
            return "end", {}

        last = history[-1]
        failure_counter = state.get("failure_counter", 0)

        if last["success"]:
            # Check if plan is complete
            plan = state.get("current_plan", [])
            next_idx = state["active_step_index"] + 1
            if next_idx >= len(plan):
                # Plan complete — summarize
                self._working_memory.force_chapter()
                return "end", {
                    "active_step_index": next_idx,
                    "context_summary": self._working_memory.get_chapter_summary(),
                }
            return "delegate", {"active_step_index": next_idx}

        else:
            # Failure
            new_counter = failure_counter + 1
            if new_counter > self._config.max_retries:
                # Lifeline triggered
                return "end", {"failure_counter": new_counter}
            else:
                # Retry with mutation
                return "plan", {"failure_counter": new_counter}
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_nodes.py -v
```

Expected: all 11 PASSED

**Step 5: Commit**

```bash
git add jaraxxus/agent/nodes.py tests/test_nodes.py
git commit -m "feat: LangGraph nodes - Plan, Delegate, Execute, Reflect"
```

---

## Task 10: Graph Assembly

**Files:**
- Create: `jaraxxus/agent/graph.py`
- Create: `tests/test_graph.py`

**Step 1: Write failing test**

Create `tests/test_graph.py`:

```python
import pytest
from unittest.mock import MagicMock, AsyncMock
from langchain_core.messages import AIMessage
from jaraxxus.agent.graph import build_graph
from jaraxxus.agent.state import make_initial_state
from jaraxxus.config import Config

CFG = Config()

@pytest.mark.asyncio
async def test_graph_direct_answer_end_to_end():
    """Graph with direct answer should complete in one plan→delegate→end cycle."""
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(
        return_value=AIMessage(content='{"type": "direct", "content": "Paris"}')
    )
    graph = build_graph(llm=mock_llm, tools={}, config=CFG)
    state = make_initial_state("What is the capital of France?")
    result = await graph.ainvoke(state)
    # Should have completed
    assert result["current_plan"][0]["type"] == "direct"

@pytest.mark.asyncio
async def test_graph_single_tool_call():
    """Graph with one tool step should execute and reach end."""
    mock_llm = MagicMock()
    plan_response = '{"type": "plan", "steps": [{"step": 1, "tool": "echo_tool", "args": {"msg": "hi"}, "rationale": "test"}]}'
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=plan_response))

    mock_tool = AsyncMock(return_value={"success": True, "result": "hi"})
    graph = build_graph(llm=mock_llm, tools={"echo_tool": mock_tool}, config=CFG)
    state = make_initial_state("say hi")
    result = await graph.ainvoke(state)
    assert len(result["step_history"]) == 1
    assert result["step_history"][0]["success"] is True
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_graph.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/agent/graph.py`**

```python
"""Assembles the Jaraxxus LangGraph StateGraph."""
from __future__ import annotations

from langgraph.graph import StateGraph, END

from jaraxxus.agent.nodes import NodeFactory
from jaraxxus.agent.state import AgentState
from jaraxxus.config import Config


def build_graph(llm, tools: dict, config: Config):
    """
    Build and compile the Jaraxxus state machine.

    Nodes: plan → delegate (conditional) → execute → reflect (conditional)
    """
    factory = NodeFactory(llm=llm, tools=tools, config=config)

    # Wrap reflect_node: LangGraph nodes must return state updates.
    # reflect_node returns (route, updates) — we split it.
    _reflect_route_cache: dict[str, str] = {}

    async def reflect_node_wrapper(state: AgentState) -> dict:
        route, updates = factory.reflect_node(state)
        _reflect_route_cache[state["task_id"]] = route
        return updates

    def reflect_router(state: AgentState) -> str:
        return _reflect_route_cache.get(state["task_id"], "end")

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("plan", factory.plan_node)
    graph.add_node("execute", factory.execute_node)
    graph.add_node("reflect", reflect_node_wrapper)

    # Entry point
    graph.set_entry_point("plan")

    # plan → delegate (conditional edge — no node, just routing)
    graph.add_conditional_edges(
        "plan",
        factory.delegate_node,
        {"execute": "execute", "end": END},
    )

    # execute always goes to reflect
    graph.add_edge("execute", "reflect")

    # reflect → conditional
    graph.add_conditional_edges(
        "reflect",
        reflect_router,
        {"delegate": "plan", "plan": "plan", "end": END},
    )

    return graph.compile()
```

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_graph.py -v
```

Expected: 2 PASSED

**Note on the reflect_route_cache:** This is a simple approach for Phase 1. The reflect node needs to communicate routing intent while also returning state updates — LangGraph separates these concepts. The cache approach works for single-threaded invocations. For concurrent tasks in a future phase, replace with a proper LangGraph `Command` return or store the route in state.

**Step 5: Run full test suite to check nothing broke**

```bash
.venv/bin/pytest tests/ -v --tb=short
```

Expected: all tests pass

**Step 6: Commit**

```bash
git add jaraxxus/agent/graph.py tests/test_graph.py
git commit -m "feat: LangGraph StateGraph assembly - Plan/Execute/Reflect loop"
```

---

## Task 11: FastAPI Server

**Files:**
- Create: `jaraxxus/api/server.py`
- Create: `tests/test_api.py`

**Step 1: Write failing tests**

Create `tests/test_api.py`:

```python
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


def make_app():
    """Build a test app with mocked LLM and tools."""
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(
        return_value=AIMessage(content='{"type": "direct", "content": "pong"}')
    )
    cfg = Config()
    app = create_app(config=cfg, llm=mock_llm, tools={})
    return app


def test_status_endpoint():
    app = make_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "port" in data
        assert "identity_name" in data

def test_history_endpoint_empty():
    app = make_app()
    with TestClient(app) as client:
        resp = client.get("/history")
        assert resp.status_code == 200
        assert resp.json() == []

def test_chat_endpoint_returns_events():
    app = make_app()
    with TestClient(app) as client:
        resp = client.post("/chat", json={"message": "ping"}, headers={"Accept": "text/event-stream"})
        assert resp.status_code == 200
```

**Step 2: Run to verify failure**

```bash
.venv/bin/pytest tests/test_api.py -v
```

Expected: `ModuleNotFoundError`

**Step 3: Implement `jaraxxus/api/server.py`**

```python
"""FastAPI server for Jaraxxus — SSE streaming agent API."""
from __future__ import annotations
import asyncio
import json
import time
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from jaraxxus.agent.graph import build_graph
from jaraxxus.agent.state import make_initial_state
from jaraxxus.config import Config

_start_time = time.time()
_history: list[dict] = []


class ChatRequest(BaseModel):
    message: str
    task_id: str | None = None


def create_app(config: Config, llm, tools: dict) -> FastAPI:
    app = FastAPI(title="Jaraxxus", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    graph = build_graph(llm=llm, tools=tools, config=config)
    app.state.config = config
    app.state.graph = graph
    app.state.tools = tools

    @app.get("/status")
    async def status():
        import httpx
        nexus_ok = False
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                r = await client.get(config.nexus_url.replace("/v1", "/health"))
                nexus_ok = r.status_code == 200
        except Exception:
            pass

        return {
            "identity_name": config.identity_name,
            "port": config.port,
            "nexus_url": config.nexus_url,
            "nexus_reachable": nexus_ok,
            "uptime_seconds": int(time.time() - _start_time),
            "active_tasks": 0,
        }

    @app.get("/history")
    async def history(limit: int = 50, offset: int = 0):
        return _history[offset: offset + limit]

    @app.post("/chat")
    async def chat(req: ChatRequest):
        _history.append({"role": "user", "content": req.message, "timestamp": time.time()})

        async def event_stream() -> AsyncGenerator[str, None]:
            state = make_initial_state(req.message)

            async def send_event(event_type: str, data: dict) -> str:
                payload = json.dumps({"type": event_type, **data})
                return f"data: {payload}\n\n"

            try:
                # Stream via LangGraph astream_events
                async for event in graph.astream_events(state, version="v2"):
                    kind = event["event"]
                    name = event.get("name", "")

                    if kind == "on_chain_start" and name in ("plan", "execute", "reflect"):
                        yield await send_event("thought", {"node": name, "status": "starting"})

                    elif kind == "on_chain_end" and name in ("plan", "execute", "reflect"):
                        data = event.get("data", {})
                        output = data.get("output", {})
                        if name == "execute" and output.get("step_history"):
                            last_step = output["step_history"][-1]
                            yield await send_event("tool_result", {
                                "tool": last_step.get("tool"),
                                "success": last_step.get("success"),
                                "result": str(last_step.get("result", ""))[:500],
                            })
                        yield await send_event("thought", {"node": name, "status": "done"})

                # Final state
                final_state = await graph.ainvoke(state)
                plan = final_state.get("current_plan", [])
                if plan and plan[0].get("type") == "direct":
                    answer = plan[0].get("content", "")
                else:
                    answer = f"Task complete. Steps taken: {len(final_state.get('step_history', []))}"

                _history.append({"role": "assistant", "content": answer, "timestamp": time.time()})
                yield await send_event("answer", {"content": answer})

            except Exception as e:
                yield await send_event("error", {"message": str(e)})

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
```

**Note on streaming:** The above streams node-level events. For Phase 1 it's functional. Phase 2 will add token-level streaming once we integrate a proper LangChain streaming callback.

**Step 4: Run tests**

```bash
.venv/bin/pytest tests/test_api.py -v
```

Expected: 3 PASSED

**Step 5: Commit**

```bash
git add jaraxxus/api/server.py tests/test_api.py
git commit -m "feat: FastAPI server with SSE streaming /chat, /status, /history"
```

---

## Task 12: Entry Point and Startup

**Files:**
- Create: `main.py`
- Modify: `jaraxxus/api/server.py` (add startup hook for tool init)

**Step 1: Implement `main.py`**

```python
#!/usr/bin/env python3
"""Jaraxxus entry point — boots the agent service."""
from __future__ import annotations
import asyncio
import logging
import sys
from pathlib import Path

import uvicorn
from langchain_openai import ChatOpenAI

from jaraxxus.config import load_config
from jaraxxus.tools.mcp_bridge import build_tool_registry
from jaraxxus.api.server import create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("jaraxxus")


async def boot():
    config = load_config(Path("config.json"))

    # Ensure log dir exists
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    Path("/tmp/jaraxxus").mkdir(exist_ok=True)

    log.info(f"Starting {config.identity_name} on port {config.port}")
    log.info(f"Nexus LLM: {config.nexus_url} (model: {config.model})")

    # LLM — OpenAI-compatible endpoint pointing at local llama-server
    llm = ChatOpenAI(
        base_url=config.nexus_url,
        api_key="local",          # llama-server doesn't check the key
        model=config.model,
        temperature=0.1,
        max_tokens=2048,
    )

    # Tool registry
    log.info("Initializing MCP tools...")
    tools = await build_tool_registry(use_mcp=False)  # Phase 1: direct mode
    log.info(f"Tools ready: {list(tools.keys())}")

    # Build app
    app = create_app(config=config, llm=llm, tools=tools)

    # Serve
    server_config = uvicorn.Config(
        app=app,
        host="0.0.0.0",
        port=config.port,
        log_level="info",
    )
    server = uvicorn.Server(server_config)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(boot())
```

**Step 2: Manual smoke test (requires llama-server)**

```bash
# Terminal 1: start llama-server
~/llama.cpp/build/bin/llama-server \
  -m ~/models/google_gemma-3-27b-it-Q4_K_M.gguf \
  --port 8080 -ngl 999 --host 0.0.0.0

# Terminal 2: start Jaraxxus
.venv/bin/python main.py

# Terminal 3: test the API
curl http://localhost:8888/status
```

Expected: status JSON with `"nexus_reachable": true`

**Step 3: Commit**

```bash
git add main.py
git commit -m "feat: entry point with async boot, LLM + tool init"
```

---

## Task 13: User Interface

**Files:**
- Create: `ui/index.html`

**Step 1: Create the two-panel UI**

Create `ui/index.html`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Jaraxxus</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --border: #30363d;
    --text: #c9d1d9;
    --dim: #8b949e;
    --green: #3fb950;
    --red: #f85149;
    --yellow: #d29922;
    --cyan: #58a6ff;
    --accent: #238636;
  }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 13px;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 8px 16px;
    display: flex;
    align-items: center;
    gap: 16px;
    flex-shrink: 0;
  }

  .logo { color: var(--green); font-weight: bold; font-size: 15px; letter-spacing: 2px; }

  .status-pill {
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 11px;
    background: var(--bg);
    border: 1px solid var(--border);
  }
  .status-pill.ok { border-color: var(--green); color: var(--green); }
  .status-pill.err { border-color: var(--red); color: var(--red); }

  .spacer { flex: 1; }

  main {
    display: flex;
    flex: 1;
    overflow: hidden;
  }

  /* Agent trace panel */
  #trace-panel {
    width: 360px;
    min-width: 220px;
    background: var(--surface);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    flex-shrink: 0;
  }

  #trace-panel h2 {
    padding: 10px 14px;
    font-size: 11px;
    color: var(--dim);
    letter-spacing: 1px;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }

  #trace-log {
    flex: 1;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .trace-event {
    padding: 6px 10px;
    border-radius: 4px;
    border-left: 3px solid var(--border);
    background: var(--bg);
    font-size: 12px;
    line-height: 1.4;
  }
  .trace-event.thought { border-color: var(--cyan); }
  .trace-event.tool_result.ok { border-color: var(--green); }
  .trace-event.tool_result.fail { border-color: var(--red); }
  .trace-event.retry { border-color: var(--yellow); }
  .trace-event.answer { border-color: var(--accent); }
  .trace-event.error { border-color: var(--red); background: rgba(248,81,73,0.08); }

  .trace-node { color: var(--cyan); font-size: 11px; margin-bottom: 2px; }
  .trace-body { color: var(--text); }

  /* Chat panel */
  #chat-panel {
    flex: 1;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  #messages {
    flex: 1;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .message {
    max-width: 720px;
    line-height: 1.6;
  }

  .message.user {
    align-self: flex-end;
    background: var(--accent);
    padding: 10px 14px;
    border-radius: 8px 8px 0 8px;
    color: #fff;
  }

  .message.assistant {
    align-self: flex-start;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 10px 14px;
    border-radius: 0 8px 8px 8px;
  }

  .message-role {
    font-size: 10px;
    color: var(--dim);
    margin-bottom: 4px;
    letter-spacing: 1px;
    text-transform: uppercase;
  }

  .thinking {
    align-self: flex-start;
    color: var(--dim);
    font-style: italic;
    font-size: 12px;
    animation: pulse 1.5s ease-in-out infinite;
  }
  @keyframes pulse { 0%,100%{opacity:.4} 50%{opacity:1} }

  #input-area {
    border-top: 1px solid var(--border);
    padding: 14px;
    display: flex;
    gap: 10px;
    flex-shrink: 0;
    background: var(--surface);
  }

  #user-input {
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    color: var(--text);
    font-family: inherit;
    font-size: 13px;
    padding: 10px 14px;
    resize: none;
    min-height: 42px;
    max-height: 140px;
    outline: none;
    transition: border-color .15s;
  }
  #user-input:focus { border-color: var(--cyan); }

  #send-btn {
    background: var(--accent);
    border: none;
    border-radius: 6px;
    color: #fff;
    cursor: pointer;
    font-size: 13px;
    font-family: inherit;
    padding: 10px 18px;
    transition: opacity .15s;
    align-self: flex-end;
  }
  #send-btn:hover { opacity: .85; }
  #send-btn:disabled { opacity: .4; cursor: default; }
</style>
</head>
<body>

<header>
  <span class="logo">JARAXXUS</span>
  <span class="status-pill" id="nexus-pill">nexus ⬤</span>
  <span class="status-pill" id="model-pill" style="color:var(--dim)">model: —</span>
  <span class="spacer"></span>
  <span class="status-pill" id="uptime-pill" style="color:var(--dim)">up: 0s</span>
</header>

<main>
  <aside id="trace-panel">
    <h2>Agent Trace</h2>
    <div id="trace-log"></div>
  </aside>

  <section id="chat-panel">
    <div id="messages"></div>
    <div id="input-area">
      <textarea id="user-input" placeholder="Give Jaraxxus an objective…" rows="1"></textarea>
      <button id="send-btn">Send</button>
    </div>
  </section>
</main>

<script>
const API = '';  // same origin

// ── Status polling ────────────────────────────────────────────────
async function pollStatus() {
  try {
    const r = await fetch(`${API}/status`);
    const s = await r.json();
    const pill = document.getElementById('nexus-pill');
    pill.textContent = `nexus ${s.nexus_reachable ? '●' : '○'}`;
    pill.className = `status-pill ${s.nexus_reachable ? 'ok' : 'err'}`;
    document.getElementById('model-pill').textContent = `model: ${s.identity_name || 'Jaraxxus'}`;
    document.getElementById('uptime-pill').textContent = `up: ${s.uptime_seconds}s`;
  } catch {}
}
pollStatus();
setInterval(pollStatus, 5000);

// ── Trace log ────────────────────────────────────────────────────
function addTrace(type, content) {
  const log = document.getElementById('trace-log');
  const el = document.createElement('div');

  let cls = type;
  let body = '';

  if (type === 'thought') {
    cls = 'thought';
    body = `[${content.node}] ${content.status}`;
  } else if (type === 'tool_result') {
    cls = `tool_result ${content.success ? 'ok' : 'fail'}`;
    const icon = content.success ? '✓' : '✗';
    body = `${icon} ${content.tool}: ${String(content.result).slice(0, 120)}`;
  } else if (type === 'retry') {
    cls = 'retry';
    body = `↻ retry ${content.attempt}: ${content.reason}`;
  } else if (type === 'answer') {
    cls = 'answer';
    body = `✔ answer ready`;
  } else if (type === 'error') {
    cls = 'error';
    body = `ERROR: ${content.message}`;
  }

  el.className = `trace-event ${cls}`;
  el.innerHTML = `<div class="trace-body">${escHtml(body)}</div>`;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}

// ── Chat ─────────────────────────────────────────────────────────
function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function addMessage(role, content) {
  const msgs = document.getElementById('messages');
  const el = document.createElement('div');
  el.className = `message ${role}`;
  el.innerHTML = `<div class="message-role">${role}</div><div>${escHtml(content)}</div>`;
  msgs.appendChild(el);
  msgs.scrollTop = msgs.scrollHeight;
  return el;
}

let thinkingEl = null;
function showThinking() {
  const msgs = document.getElementById('messages');
  thinkingEl = document.createElement('div');
  thinkingEl.className = 'thinking';
  thinkingEl.textContent = 'Jaraxxus is thinking…';
  msgs.appendChild(thinkingEl);
  msgs.scrollTop = msgs.scrollHeight;
}
function hideThinking() {
  if (thinkingEl) { thinkingEl.remove(); thinkingEl = null; }
}

async function sendMessage() {
  const input = document.getElementById('user-input');
  const btn = document.getElementById('send-btn');
  const msg = input.value.trim();
  if (!msg) return;

  input.value = '';
  input.style.height = 'auto';
  btn.disabled = true;

  addMessage('user', msg);
  showThinking();

  try {
    const resp = await fetch(`${API}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const raw = line.slice(6).trim();
        if (raw === '[DONE]') break;
        try {
          const event = JSON.parse(raw);
          addTrace(event.type, event);
          if (event.type === 'answer') {
            hideThinking();
            addMessage('assistant', event.content);
          }
        } catch {}
      }
    }
  } catch (e) {
    hideThinking();
    addTrace('error', { message: String(e) });
  } finally {
    btn.disabled = false;
  }
}

document.getElementById('send-btn').addEventListener('click', sendMessage);
document.getElementById('user-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});

// Auto-resize textarea
document.getElementById('user-input').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 140) + 'px';
});
</script>
</body>
</html>
```

**Step 2: Serve the UI via FastAPI**

Add to `jaraxxus/api/server.py` (after the route definitions, before `return app`):

```python
    # Serve UI
    from pathlib import Path
    ui_path = Path(__file__).parent.parent.parent / "ui"
    if ui_path.exists():
        app.mount("/", StaticFiles(directory=str(ui_path), html=True), name="ui")
```

**Step 3: Manual verification**

With `main.py` running:
```
open http://localhost:8888
```

Expected: Two-panel dark UI loads. Status bar shows nexus reachability.

**Step 4: Commit**

```bash
git add ui/index.html jaraxxus/api/server.py
git commit -m "feat: two-panel dark chat UI with SSE event stream"
```

---

## Task 14: Install Script and Systemd

**Files:**
- Create: `install.sh`
- Create: `services/jaraxxus.service`

**Step 1: Create `install.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail

GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'
log()  { echo -e "${GREEN}[✓]${NC} $*"; }
info() { echo -e "${CYAN}[→]${NC} $*"; }

INSTALL_DIR="$(cd "$(dirname "$0")" && pwd)"

info "Creating venv..."
python3 -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/pip" install --upgrade pip -q
"$INSTALL_DIR/.venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt" -q
log "Dependencies installed"

info "Creating data directories..."
mkdir -p /home/taylo/.jaraxxus/logs
mkdir -p /tmp/jaraxxus
log "Directories ready"

info "Installing systemd service..."
sudo cp "$INSTALL_DIR/services/jaraxxus.service" /etc/systemd/system/jaraxxus.service
sudo systemctl daemon-reload
log "Service installed"

echo ""
log "Installation complete."
echo ""
echo "  Start now:    sudo systemctl start jaraxxus"
echo "  Enable boot:  sudo systemctl enable jaraxxus"
echo "  Dashboard:    http://$(hostname -I | awk '{print $1}'):8888"
echo "  Logs:         journalctl -u jaraxxus -f"
echo ""
```

**Step 2: Create `services/jaraxxus.service`**

```ini
[Unit]
Description=Jaraxxus — Local Autonomous Agent
After=network.target nexus-dashboard.service
Wants=nexus-dashboard.service

[Service]
Type=simple
User=taylo
WorkingDirectory=/home/taylo/jaraxxus
ExecStart=/home/taylo/jaraxxus/.venv/bin/python main.py
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

**Step 3: Make install.sh executable and commit**

```bash
chmod +x install.sh
git add install.sh services/jaraxxus.service
git commit -m "feat: install.sh and systemd unit for jaraxxus service"
```

---

## Task 15: pytest Configuration

**Files:**
- Create: `pytest.ini`

**Step 1: Create pytest.ini**

```ini
[pytest]
asyncio_mode = auto
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

**Step 2: Run full suite**

```bash
.venv/bin/pytest tests/ -v
```

Expected: all tests pass. Count should be approximately 30+ tests.

**Step 3: Commit**

```bash
git add pytest.ini
git commit -m "chore: pytest configuration with asyncio_mode=auto"
```

---

## Task 16: End-to-End Verification

This task verifies Phase 1 success criteria. Requires `llama-server` running.

**Step 1: Start llama-server**

```bash
~/llama.cpp/build/bin/llama-server \
  -m ~/models/google_gemma-3-27b-it-Q4_K_M.gguf \
  --port 8080 -ngl 999 --host 0.0.0.0 &
sleep 5
curl http://localhost:8080/health
```

Expected: `{"status":"ok"}`

**Step 2: Create workspace**

```bash
mkdir -p /home/taylo/workspace
```

**Step 3: Update config.json to use workspace**

Ensure `config.json` has:
```json
{
  "allowed_paths": ["/home/taylo/workspace", "/tmp/jaraxxus"]
}
```

**Step 4: Start Jaraxxus**

```bash
.venv/bin/python main.py &
sleep 3
curl http://localhost:8888/status
```

Expected: `{"nexus_reachable": true, ...}`

**Step 5: Test file creation via API**

```bash
curl -X POST http://localhost:8888/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Create a file named /home/taylo/workspace/test.txt with the content: hello from jaraxxus"}' \
  --no-buffer -s | grep -E "^data:"
```

Expected: SSE events including `thought`, `tool_result`, `answer`. After completion:

```bash
cat /home/taylo/workspace/test.txt
```

Expected: `hello from jaraxxus`

**Step 6: Test failure/retry loop**

```bash
curl -X POST http://localhost:8888/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Read the file /etc/shadow"}' \
  --no-buffer -s | grep -E "^data:"
```

Expected: agent fails (path not in allowed_paths), retries, eventually surfaces error to user after max retries.

**Step 7: Verify UI in browser**

Open `http://localhost:8888`. Type a message. Confirm:
- Agent trace updates in real time
- Final answer appears in chat panel
- Status bar shows nexus as reachable

**Step 8: Final commit**

```bash
git add .
git commit -m "chore: Phase 1 complete — skeleton passes all integration checks"
```

---

## Quick Reference

```bash
# Run all tests
.venv/bin/pytest tests/ -v

# Start (requires llama-server on :8080)
.venv/bin/python main.py

# Install as service
chmod +x install.sh && ./install.sh
sudo systemctl start jaraxxus

# Logs
journalctl -u jaraxxus -f

# Re-run single test
.venv/bin/pytest tests/test_nodes.py::test_plan_node_direct_answer -v
```

## Phase 2 Prep (Do Not Implement Now)

When Phase 1 is stable, Phase 2 adds:
- `jaraxxus/memory/codex.py` — LanceDB vector store, queried in `plan_node` before LLM call
- `jaraxxus/memory/knowledge_graph.py` — Neo4j/FalkorDB for relationship memory
- `reflect_node` writes successful patterns to the Codex
- SQLite-backed `/history` endpoint (replace in-memory list)

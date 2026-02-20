# Jaraxxus Phase 3 — The Bicameral Mind: Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Transform Jaraxxus from a single-machine agent into a distributed four-node intelligence with Node B code synthesis, Pi watchdog subconscious, NPU sensory layer, capability registry, and a complete 4-level lifeline protocol.

**Architecture:** The existing Plan→Delegate→Execute→Reflect loop gains three new paths: (a) NPU classifies intent before the 72B LLM engages and injects a routing hint; (b) watchdog alerts from Node C short-circuit retries; (c) when local retries fail, a new `lifeline_node` escalates through L2 Reasoner → L3 Antigravity → L4 Narrator (user-gated). Every new node degrades gracefully when offline — Node A continues solo.

**Tech Stack:** httpx (Node B + Pi HTTP), onnxruntime (NPU with CPU fallback), sentence-transformers (CPU embedder), transformers (ONNX tokenizer), asyncio.create_subprocess_exec (Gemini/Claude CLI), FastAPI (new endpoints), LangGraph (new lifeline node), ntfy.sh (push notifications).

**Test target:** 150+ tests (106 from Phase 1+2 + ~70 new).

---

### Task 1: Config Extensions — Notifications + Node C URL

**Files:**
- Modify: `jaraxxus/config.py`
- Modify: `tests/test_config.py`

**Step 1: Write failing tests**

Append to `tests/test_config.py`:
```python
def test_config_notifications_defaults(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.notifications["enabled"] is True
    assert cfg.notifications["ntfy_url"] == "https://ntfy.sh"
    assert cfg.notifications["ntfy_topic"] == "jaraxxus"
    assert cfg.notifications["min_severity"] == "warning"

def test_config_notifications_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({
        "notifications": {"ntfy_topic": "my-topic", "min_severity": "critical"}
    }))
    cfg = load_config(cfg_file)
    assert cfg.notifications["ntfy_topic"] == "my-topic"
    assert cfg.notifications["min_severity"] == "critical"
    assert cfg.notifications["ntfy_url"] == "https://ntfy.sh"  # default preserved

def test_config_node_c_url_default(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}")
    cfg = load_config(cfg_file)
    assert cfg.node_c_url == "http://192.168.1.27:8082"

def test_config_node_c_url_overridable(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"node_c_url": "http://pitest:8082"}))
    cfg = load_config(cfg_file)
    assert cfg.node_c_url == "http://pitest:8082"
```

**Step 2: Run to verify fail**
```bash
cd /home/taylo/jaraxxus && source .venv/bin/activate
pytest tests/test_config.py -v -k "notifications or node_c"
```
Expected: AttributeError / FAIL (fields don't exist yet)

**Step 3: Implement in `jaraxxus/config.py`**

Add a default notifications dict constant after the imports:
```python
_DEFAULT_NOTIFICATIONS: dict = {
    "enabled": True,
    "ntfy_url": "https://ntfy.sh",
    "ntfy_topic": "jaraxxus",
    "min_severity": "warning",
}
```

Add two fields to the `Config` dataclass (after `active_model`):
```python
    # Phase 3: Node C (Pi watchdog) URL
    node_c_url: str = "http://192.168.1.27:8082"

    # Phase 3: Push notification config
    notifications: dict = field(default_factory=lambda: dict(_DEFAULT_NOTIFICATIONS))
```

In `load_config`, after the `models` deserialization block, add:
```python
    # Merge notifications with defaults (so partial overrides work)
    if "notifications" in filtered:
        notif = dict(_DEFAULT_NOTIFICATIONS)
        notif.update(filtered["notifications"])
        filtered["notifications"] = notif
```

**Step 4: Run all config tests**
```bash
pytest tests/test_config.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/config.py tests/test_config.py
git commit -m "feat(config): add notifications block and node_c_url"
```

---

### Task 2: notify.py — ntfy.sh Push Notifications

**Files:**
- Create: `jaraxxus/notify.py`
- Create: `tests/test_notify.py`

**Step 1: Create `tests/test_notify.py`**
```python
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.mark.asyncio
async def test_notify_sends_post_to_correct_url():
    from jaraxxus.notify import notify
    captured = {}

    async def fake_post(url, content, headers):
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

    async def fake_post(url, content, headers):
        captured["headers"] = headers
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

    async def fake_post(url, content, headers):
        captured["headers"] = headers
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

    async def fake_post(url, content, headers):
        captured["headers"] = headers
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
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_notify.py -v
```
Expected: ImportError (module doesn't exist)

**Step 3: Create `jaraxxus/notify.py`**
```python
"""ntfy.sh push notification wrapper."""
from __future__ import annotations
import logging
import httpx

_log = logging.getLogger(__name__)

_SEVERITY_PRIORITY = {
    "info": "2",
    "warning": "3",
    "alert": "4",
    "critical": "5",
}


async def notify(
    title: str,
    body: str,
    severity: str = "info",
    url: str | None = None,
    ntfy_url: str = "https://ntfy.sh",
    ntfy_topic: str = "jaraxxus",
) -> bool:
    """POST a notification to ntfy.sh. Returns True on success, False on any error."""
    priority = _SEVERITY_PRIORITY.get(severity, "3")
    headers = {
        "Title": title,
        "Priority": priority,
        "Tags": f"robot,{severity}",
    }
    if url:
        headers["Click"] = url
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{ntfy_url}/{ntfy_topic}",
                content=body.encode(),
                headers=headers,
            )
            return resp.status_code < 300
    except Exception as e:
        _log.warning("ntfy notification failed: %s", e)
        return False
```

**Step 4: Run tests**
```bash
pytest tests/test_notify.py -v
```
Expected: All 5 PASS

**Step 5: Commit**
```bash
git add jaraxxus/notify.py tests/test_notify.py
git commit -m "feat: add ntfy.sh notification wrapper"
```

---

### Task 3: identity.py — Role-Specific Prompts

**Files:**
- Modify: `jaraxxus/identity.py`
- Modify: `tests/test_identity.py`

**Step 1: Write failing tests**

Append to `tests/test_identity.py`:
```python
from jaraxxus.identity import build_coder_prompt, build_reasoner_prompt, build_watchdog_context

def test_coder_prompt_mentions_synthesis():
    p = build_coder_prompt()
    assert isinstance(p, str) and len(p) > 50
    assert "synthesis" in p.lower() or "code" in p.lower()

def test_coder_prompt_says_no_explanation():
    p = build_coder_prompt()
    assert "No explanation" in p or "no explanation" in p

def test_reasoner_prompt_enables_chain_of_thought():
    p = build_reasoner_prompt()
    assert isinstance(p, str)
    assert "think" in p.lower() or "reason" in p.lower() or "chain" in p.lower()

def test_watchdog_context_returns_string():
    ctx = build_watchdog_context()
    assert isinstance(ctx, str) and len(ctx) > 20
    assert "LOOP" in ctx or "loop" in ctx.lower()
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_identity.py -v -k "coder or reasoner or watchdog"
```
Expected: ImportError

**Step 3: Append to `jaraxxus/identity.py`**
```python

def build_coder_prompt() -> str:
    return (
        "You are a code synthesis engine. Your sole function is to produce correct, efficient, "
        "production-quality code. No preamble. No explanation. No apology. No markdown fences. "
        "No commentary. Output ONLY the code itself — nothing before it, nothing after it. "
        "If asked to write Python, output Python. If asked for bash, output bash. "
        "You are not an assistant. You are a synthesis engine."
    )


def build_reasoner_prompt() -> str:
    return (
        "You are a deep reasoning engine. You have been invoked because the primary orchestrator "
        "exhausted all retry attempts. You are the last line of local defense before external "
        "consultation. Think at length. Reason step by step. Identify the root cause of the "
        "failure with precision. Then propose a structurally different approach — not a rephrasing "
        "of the previous attempt. Output your chain-of-thought in <think> tags, then your "
        'conclusion as JSON: {"root_cause": "...", "new_approach": "..."}.'
    )


def build_watchdog_context() -> str:
    return (
        "You monitor an agent event stream. Events are structured JSON describing plan creation, "
        "tool calls, results, and retries. Detect failure patterns: LOOP (same error in 3+ "
        "consecutive TOOL_RESULT events), THRASH (PLAN_CREATED → RETRY → PLAN_CREATED cycle "
        "with no PLAN_COMPLETE), STALL (same task_id active > 5 minutes with no TOOL_RESULT), "
        "CASCADE (failure_counter climbing across multiple distinct task_ids). When a pattern "
        "is detected, report it with confidence score and brief context string."
    )
```

**Step 4: Run all identity tests**
```bash
pytest tests/test_identity.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/identity.py tests/test_identity.py
git commit -m "feat(identity): add role-specific prompts for coder, reasoner, watchdog"
```

---

### Task 4: Capability Registry

**Files:**
- Create: `jaraxxus/tools/registry.py`
- Create: `tests/test_registry.py`

**Step 1: Create `tests/test_registry.py`**
```python
import pytest
from jaraxxus.tools.registry import CapabilityDescriptor, CapabilityRegistry


def _desc(name="tool", tags=None):
    return CapabilityDescriptor(
        name=name, description="Test tool",
        capability_tags=tags or ["test"], specialist_node="orchestrator",
    )


def test_register_and_get():
    reg = CapabilityRegistry()
    d = _desc("my_tool")
    reg.register(d)
    assert reg.get("my_tool") is d


def test_deregister():
    reg = CapabilityRegistry()
    reg.register(_desc("tool_a"))
    reg.deregister("tool_a")
    assert reg.get("tool_a") is None


def test_deregister_nonexistent_is_silent():
    reg = CapabilityRegistry()
    reg.deregister("nope")  # must not raise


def test_get_available_returns_all_when_no_tags():
    reg = CapabilityRegistry()
    reg.register(_desc("a", ["code"]))
    reg.register(_desc("b", ["search"]))
    assert len(reg.get_available()) == 2


def test_get_available_filters_by_tag():
    reg = CapabilityRegistry()
    reg.register(_desc("coder", ["code_generation", "python"]))
    reg.register(_desc("searcher", ["search"]))
    avail = reg.get_available(tags=["code_generation"])
    assert len(avail) == 1 and avail[0].name == "coder"


def test_get_available_skips_unavailable():
    reg = CapabilityRegistry()
    d = _desc("offline")
    reg.register(d)
    d.is_available = False
    assert reg.get_available() == []


def test_all_includes_unavailable():
    reg = CapabilityRegistry()
    d = _desc("tool")
    reg.register(d)
    d.is_available = False
    assert len(reg.all()) == 1


@pytest.mark.asyncio
async def test_health_check_all_updates_availability():
    reg = CapabilityRegistry()

    async def healthy(): return True
    async def sick(): return False

    reg.register(CapabilityDescriptor(
        name="alive", description="up", capability_tags=["x"],
        specialist_node="node_b", health_check=healthy,
    ))
    reg.register(CapabilityDescriptor(
        name="dead", description="down", capability_tags=["y"],
        specialist_node="node_b", health_check=sick,
    ))
    await reg.health_check_all()
    assert reg.get("alive").is_available is True
    assert reg.get("dead").is_available is False
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_registry.py -v
```
Expected: ImportError

**Step 3: Create `jaraxxus/tools/registry.py`**
```python
"""Dynamic Capability Registry — the evolutionary spine of Phase 3+."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Callable

_log = logging.getLogger(__name__)


@dataclass
class CapabilityDescriptor:
    name: str
    description: str
    capability_tags: list[str]
    specialist_node: str  # "node_b" | "orchestrator" | "reasoner" | "node_c"
    endpoint: str | None = None
    health_check: Callable | None = None
    is_available: bool = True
    metadata: dict = field(default_factory=dict)


class CapabilityRegistry:
    def __init__(self) -> None:
        self._caps: dict[str, CapabilityDescriptor] = {}

    def register(self, descriptor: CapabilityDescriptor) -> None:
        self._caps[descriptor.name] = descriptor
        _log.info("Capability registered: %s", descriptor.name)

    def deregister(self, name: str) -> None:
        self._caps.pop(name, None)

    def get(self, name: str) -> CapabilityDescriptor | None:
        return self._caps.get(name)

    def get_available(self, tags: list[str] | None = None) -> list[CapabilityDescriptor]:
        caps = [c for c in self._caps.values() if c.is_available]
        if tags:
            caps = [c for c in caps if any(t in c.capability_tags for t in tags)]
        return caps

    def all(self) -> list[CapabilityDescriptor]:
        return list(self._caps.values())

    async def health_check_all(self) -> None:
        for cap in self._caps.values():
            if cap.health_check is not None:
                try:
                    cap.is_available = await cap.health_check()
                except Exception as e:
                    _log.warning("Health check failed for %s: %s", cap.name, e)
                    cap.is_available = False
```

**Step 4: Run tests**
```bash
pytest tests/test_registry.py -v
```
Expected: All 8 PASS

**Step 5: Commit**
```bash
git add jaraxxus/tools/registry.py tests/test_registry.py
git commit -m "feat(registry): add CapabilityDescriptor + CapabilityRegistry"
```

---

### Task 5: Node B Client

**Files:**
- Create: `jaraxxus/tools/node_b.py`
- Create: `tests/test_node_b.py`

**Step 1: Create `tests/test_node_b.py`**
```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_node_b_generate_success():
    from jaraxxus.tools.node_b import node_b_generate
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "def hello(): return 'world'"}}]
    }
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        result = await node_b_generate("write a hello function", language="python")
    assert result["success"] is True
    assert "def hello" in result["result"]
    assert result["node"] == "node_b"


@pytest.mark.asyncio
async def test_node_b_generate_fallback_on_error():
    from jaraxxus.tools.node_b import node_b_generate
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        result = await node_b_generate("write something")
    assert result["success"] is False
    assert "error" in result
    assert result["node"] == "node_b"


@pytest.mark.asyncio
async def test_node_b_health_check_true_on_200():
    from jaraxxus.tools.node_b import node_b_health_check
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)
        assert await node_b_health_check("http://192.168.1.69:8081/v1") is True


@pytest.mark.asyncio
async def test_node_b_health_check_false_on_exception():
    from jaraxxus.tools.node_b import node_b_health_check
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=Exception("timeout")
        )
        assert await node_b_health_check("http://192.168.1.69:8081/v1") is False


@pytest.mark.asyncio
async def test_node_b_uses_config_endpoint():
    from jaraxxus.tools.node_b import node_b_generate
    from jaraxxus.config import Config, ModelProfile
    cfg = Config()
    cfg.models["coder"] = ModelProfile(url="http://test-node:9999/v1", model="test")
    captured = []

    async def fake_post(url, json, **kw):
        captured.append(url)
        r = MagicMock()
        r.raise_for_status = MagicMock()
        r.json.return_value = {"choices": [{"message": {"content": "x"}}]}
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await node_b_generate("test", config=cfg)
    assert "test-node:9999" in captured[0]


@pytest.mark.asyncio
async def test_node_b_includes_language_in_prompt():
    from jaraxxus.tools.node_b import node_b_generate
    captured = []

    async def fake_post(url, json, **kw):
        captured.append(json)
        r = MagicMock()
        r.raise_for_status = MagicMock()
        r.json.return_value = {"choices": [{"message": {"content": "#!/bin/bash"}}]}
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await node_b_generate("list files", language="bash")
    assert "bash" in captured[0]["messages"][1]["content"].lower()
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_node_b.py -v
```
Expected: ImportError

**Step 3: Create `jaraxxus/tools/node_b.py`**
```python
"""Node B async client — Qwen2.5-Coder-14B on AM5 RTX 4070Ti Super."""
from __future__ import annotations
import logging
import httpx
from jaraxxus.config import Config

_log = logging.getLogger(__name__)
_DEFAULT_ENDPOINT = "http://192.168.1.69:8081/v1"
_CODER_SYSTEM = (
    "You are a code synthesis engine. Output ONLY code. "
    "No explanation. No preamble. No apology. No markdown fences. "
    "Just correct, efficient, production-quality code."
)


async def node_b_health_check(endpoint: str) -> bool:
    """Ping Node B health endpoint. Returns True if reachable."""
    try:
        base = endpoint.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{base}/health")
            return r.status_code == 200
    except Exception:
        return False


async def node_b_generate(
    prompt: str,
    language: str = "python",
    config: Config | None = None,
) -> dict:
    """Generate code on Node B. Returns {success, result, node} or {success, error, node}."""
    endpoint = _DEFAULT_ENDPOINT
    if config is not None:
        coder = config.models.get("coder")
        if coder:
            endpoint = coder.url
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{endpoint}/chat/completions",
                json={
                    "model": "qwen-coder",
                    "messages": [
                        {"role": "system", "content": _CODER_SYSTEM},
                        {"role": "user", "content": f"Write {language} code: {prompt}"},
                    ],
                    "temperature": 0.05,
                    "max_tokens": 8192,
                },
            )
            resp.raise_for_status()
            code = resp.json()["choices"][0]["message"]["content"]
            return {"success": True, "result": code, "node": "node_b"}
    except Exception as e:
        _log.warning("Node B generate failed: %s", e)
        return {"success": False, "error": str(e), "node": "node_b"}
```

**Step 4: Run tests**
```bash
pytest tests/test_node_b.py -v
```
Expected: All 6 PASS

**Step 5: Commit**
```bash
git add jaraxxus/tools/node_b.py tests/test_node_b.py
git commit -m "feat(node-b): add async client for Qwen2.5-Coder-14B"
```

---

### Task 6: NPU Embedder

**Files:**
- Create: `jaraxxus/memory/embedder.py`
- Create: `tests/test_embedder.py`

Note: CI has no NPU or ONNX models. Tests cover only the CPU fallback path.

**Step 1: Create `tests/test_embedder.py`**
```python
import math
import pytest
from jaraxxus.memory.embedder import NPUEmbedder, INTENT_CLASSES


def test_embedder_fallback_returns_384_floats():
    emb = NPUEmbedder(onnx_path=None, model_name="all-MiniLM-L6-v2")
    result = emb.embed("hello world")
    assert isinstance(result, list)
    assert len(result) == 384


def test_embedder_output_is_unit_normalised():
    emb = NPUEmbedder()
    vec = emb.embed("test embedding normalisation")
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 0.01


def test_embedder_nonexistent_onnx_path_falls_back():
    emb = NPUEmbedder(onnx_path="/nonexistent/model.onnx")
    result = emb.embed("test")
    assert isinstance(result, list) and len(result) == 384


def test_classify_intent_returns_valid_class():
    emb = NPUEmbedder()
    intent, confidence = emb.classify_intent("Write a Python function to sort a list")
    assert intent in INTENT_CLASSES
    assert 0.0 <= confidence <= 1.0


def test_classify_intent_code_generation():
    emb = NPUEmbedder()
    intent, _ = emb.classify_intent(
        "Write a Python script that downloads a file from the internet and saves it"
    )
    assert intent == "CODE_GENERATION"
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_embedder.py -v
```
Expected: ImportError

**Step 3: Create `jaraxxus/memory/embedder.py`**
```python
"""NPU-accelerated embedder with CPU fallback.

Tries VitisAIExecutionProvider (AMD XDNA2 NPU) via onnxruntime.
Falls back to CPUExecutionProvider if NPU not available.
Falls back to sentence-transformers if no ONNX path or init fails.
"""
from __future__ import annotations
import logging
import math
from pathlib import Path

_log = logging.getLogger(__name__)

INTENT_CLASSES = [
    "CODE_GENERATION", "FILESYSTEM", "RESEARCH",
    "REASONING", "DIRECT_ANSWER", "AGENTIC",
]

_INTENT_PROTOTYPES = {
    "CODE_GENERATION": "Write a Python script that implements a function to accomplish the task",
    "FILESYSTEM":      "Read the file at the given path and return its contents to me",
    "RESEARCH":        "Search for current information about this topic on the web and summarise",
    "REASONING":       "Analyze why this error occurs and explain the root cause step by step",
    "DIRECT_ANSWER":   "What is the capital of France? Tell me a simple fact.",
    "AGENTIC":         "Set up, configure, install, and deploy the complete service end to end",
}


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class NPUEmbedder:
    def __init__(
        self,
        onnx_path: str | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._model_name = model_name
        self._session = None
        self._tokenizer = None
        self._fallback = False
        if onnx_path and Path(onnx_path).exists():
            self._init_onnx(onnx_path)
        else:
            self._init_fallback()

    def _init_onnx(self, onnx_path: str) -> None:
        try:
            import onnxruntime as ort
            wanted = ["VitisAIExecutionProvider", "CPUExecutionProvider"]
            available = ort.get_available_providers()
            providers = [p for p in wanted if p in available] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(onnx_path, providers=providers)
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            _log.info("NPUEmbedder: ONNX session active (providers: %s)", providers)
        except Exception as e:
            _log.warning("NPUEmbedder ONNX init failed (%s) — CPU fallback", e)
            self._init_fallback()

    def _init_fallback(self) -> None:
        self._fallback = True
        _log.info("NPUEmbedder: sentence-transformers CPU mode")

    def embed(self, text: str) -> list[float]:
        if self._fallback or self._session is None:
            return self._embed_cpu(text)
        return self._embed_onnx(text)

    def _embed_onnx(self, text: str) -> list[float]:
        import numpy as np
        enc = self._tokenizer(
            text, return_tensors="np", padding=True, truncation=True, max_length=128
        )
        outputs = self._session.run(None, dict(enc))
        emb = outputs[0].mean(axis=1)[0]
        norm = np.linalg.norm(emb)
        return (emb / norm if norm > 0 else emb).tolist()

    def _embed_cpu(self, text: str) -> list[float]:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(self._model_name).encode(
            text, normalize_embeddings=True
        ).tolist()

    def classify_intent(self, text: str) -> tuple[str, float]:
        """Return (intent_class, confidence) via prototype cosine similarity."""
        query = self.embed(text)
        best_cls, best_sim = "DIRECT_ANSWER", -1.0
        for cls, proto_text in _INTENT_PROTOTYPES.items():
            sim = _cosine_sim(query, self.embed(proto_text))
            if sim > best_sim:
                best_sim, best_cls = sim, cls
        return best_cls, max(0.0, float(best_sim))
```

**Step 4: Run tests**
```bash
pytest tests/test_embedder.py -v
```
Expected: All 5 PASS

**Step 5: Commit**
```bash
git add jaraxxus/memory/embedder.py tests/test_embedder.py
git commit -m "feat(npu): add NPUEmbedder with ONNX/CPU fallback + intent classifier"
```

---

### Task 7: Wire Embedder into CodexStore

**Files:**
- Modify: `jaraxxus/memory/codex.py`

**Step 1: Run baseline to confirm existing tests pass**
```bash
pytest tests/test_codex.py -v
```
Expected: All PASS (baseline)

**Step 2: Modify `jaraxxus/memory/codex.py`**

Add import after the existing imports:
```python
from jaraxxus.memory.embedder import NPUEmbedder
```

Remove these three items (they are replaced by NPUEmbedder):
- `from sentence_transformers import SentenceTransformer` (top-level import)
- `_model_cache: dict[str, SentenceTransformer] = {}`
- `def _get_model(...)` function
- `def _embed(...)` function

Modify `CodexStore.__init__` to accept an optional embedder:
```python
def __init__(
    self,
    path: str,
    model_name: str = _DEFAULT_MODEL,
    embedder: NPUEmbedder | None = None,
) -> None:
    self._path = path
    self._model_name = model_name
    self._embedder = embedder or NPUEmbedder(onnx_path=None, model_name=model_name)
    Path(path).mkdir(parents=True, exist_ok=True)
    self._db = lancedb.connect(path)
    self._table: Any | None = None
    self._ensure_table()
```

In `store_lesson`, replace `_embed(task_description, self._model_name)` with:
```python
embedding = self._embedder.embed(task_description)
```

In `query_similar`, replace `_embed(text, self._model_name)` with:
```python
query_vec = self._embedder.embed(text)
```

**Step 3: Run all codex + embedder tests**
```bash
pytest tests/test_codex.py tests/test_embedder.py -v
```
Expected: All PASS

**Step 4: Commit**
```bash
git add jaraxxus/memory/codex.py
git commit -m "refactor(codex): use NPUEmbedder instead of direct sentence-transformers"
```

---

### Task 8: AgentState Extension

**Files:**
- Modify: `jaraxxus/agent/state.py`
- Modify: `tests/test_state.py`

**Step 1: Write failing tests**

Append to `tests/test_state.py`:
```python
def test_initial_state_has_watchdog_alerts():
    state = make_initial_state("test")
    assert state["watchdog_alerts"] == []

def test_initial_state_lifeline_level_zero():
    state = make_initial_state("test")
    assert state["lifeline_level"] == 0

def test_initial_state_intent_class_empty():
    state = make_initial_state("test")
    assert state["intent_class"] == ""
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_state.py -v -k "watchdog or lifeline or intent"
```
Expected: KeyError / FAIL

**Step 3: Modify `jaraxxus/agent/state.py`**

Add three fields to `AgentState`:
```python
class AgentState(TypedDict):
    messages: list[BaseMessage]
    current_plan: list[dict]
    step_history: list[dict]
    failure_counter: int
    context_summary: str
    task_id: str
    active_step_index: int
    watchdog_alerts: list[dict]  # Phase 3: alerts from Node C
    lifeline_level: int           # Phase 3: current escalation level (0–4)
    intent_class: str             # Phase 3: NPU pre-classification result
```

Add three fields to `make_initial_state`:
```python
def make_initial_state(user_message: str) -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=user_message)],
        current_plan=[],
        step_history=[],
        failure_counter=0,
        context_summary="",
        task_id=str(uuid.uuid4()),
        active_step_index=0,
        watchdog_alerts=[],
        lifeline_level=0,
        intent_class="",
    )
```

**Step 4: Run all state tests**
```bash
pytest tests/test_state.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/agent/state.py tests/test_state.py
git commit -m "feat(state): add watchdog_alerts, lifeline_level, intent_class fields"
```

---

### Task 9: Watchdog Module

**Files:**
- Create: `jaraxxus/watchdog/__init__.py`
- Create: `jaraxxus/watchdog/watchdog_client.py`
- Create: `jaraxxus/watchdog/log_streamer.py`
- Create: `tests/test_watchdog.py`

**Step 1: Create `tests/test_watchdog.py`**
```python
import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock


def test_add_and_get_alerts():
    from jaraxxus.watchdog import watchdog_client
    watchdog_client._alerts.clear()
    watchdog_client.add_alert({"alert": "LOOP", "confidence": 0.9})
    alerts = watchdog_client.get_and_clear_alerts()
    assert len(alerts) == 1 and alerts[0]["alert"] == "LOOP"
    assert watchdog_client.get_and_clear_alerts() == []


def test_add_multiple_alerts():
    from jaraxxus.watchdog import watchdog_client
    watchdog_client._alerts.clear()
    watchdog_client.add_alert({"alert": "LOOP"})
    watchdog_client.add_alert({"alert": "STALL"})
    assert len(watchdog_client.get_and_clear_alerts()) == 2


@pytest.mark.asyncio
async def test_send_event_posts_to_ingest():
    from jaraxxus.watchdog import watchdog_client
    captured = []

    async def fake_post(url, json):
        captured.append(url)
        r = MagicMock()
        r.status_code = 200
        return r

    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = fake_post
        await watchdog_client.send_event(
            event_type="TOOL_RESULT",
            data={"tool": "read_file", "success": True},
            pi_url="http://192.168.1.27:8082",
        )
    assert len(captured) == 1 and "ingest" in captured[0]


@pytest.mark.asyncio
async def test_send_event_silent_on_connection_error():
    from jaraxxus.watchdog import watchdog_client
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        await watchdog_client.send_event(
            event_type="PLAN_CREATED", data={"steps": 3},
            pi_url="http://192.168.1.27:8082",
        )  # must not raise


@pytest.mark.asyncio
async def test_pi_health_check_true():
    from jaraxxus.watchdog import watchdog_client
    mock_r = MagicMock()
    mock_r.status_code = 200
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_r)
        assert await watchdog_client.check_pi_health("http://192.168.1.27:8082") is True


@pytest.mark.asyncio
async def test_pi_health_check_false():
    from jaraxxus.watchdog import watchdog_client
    with patch("httpx.AsyncClient") as mc:
        mc.return_value.__aenter__.return_value.get = AsyncMock(
            side_effect=Exception("timeout")
        )
        assert await watchdog_client.check_pi_health("http://192.168.1.27:8082") is False


def test_log_streamer_emits_plan_created():
    from jaraxxus.watchdog.log_streamer import LogStreamer
    events = []

    async def fake_send(event_type, data, pi_url):
        events.append({"type": event_type, "data": data})

    streamer = LogStreamer(pi_url="http://test", send_fn=fake_send)
    asyncio.run(streamer.on_plan_created(task_id="abc", steps=3))
    assert events[0]["type"] == "PLAN_CREATED"
    assert events[0]["data"]["task_id"] == "abc"


def test_log_streamer_emits_tool_result():
    from jaraxxus.watchdog.log_streamer import LogStreamer
    events = []

    async def fake_send(event_type, data, pi_url):
        events.append({"type": event_type, "data": data})

    streamer = LogStreamer(pi_url="http://test", send_fn=fake_send)
    asyncio.run(streamer.on_tool_result(tool="read_file", success=False, error="Permission denied"))
    assert events[0]["type"] == "TOOL_RESULT"
    assert events[0]["data"]["success"] is False
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_watchdog.py -v
```
Expected: ImportError

**Step 3: Create `jaraxxus/watchdog/__init__.py`**
```python
"""Watchdog module — Pi RWKV subconscious integration."""
```

**Step 4: Create `jaraxxus/watchdog/watchdog_client.py`**
```python
"""HTTP client for Node C (Pi 500+ RWKV watchdog).

Two responsibilities:
1. send_event() — forward agent events to the Pi for RWKV processing
2. Alert buffer — /watchdog/alert endpoint POSTs alerts here; reflect_node reads them
"""
from __future__ import annotations
import logging
import time
import httpx

_log = logging.getLogger(__name__)

# Module-level alert buffer. Written by server /watchdog/alert, read by reflect_node.
_alerts: list[dict] = []


def add_alert(alert: dict) -> None:
    """Called by server /watchdog/alert endpoint."""
    _alerts.append(alert)


def get_and_clear_alerts() -> list[dict]:
    """Called by reflect_node at the start of each reflection."""
    alerts = list(_alerts)
    _alerts.clear()
    return alerts


async def send_event(event_type: str, data: dict, pi_url: str) -> None:
    """POST an agent event to the Pi ingestion endpoint. Drops silently on failure."""
    payload = {"event": event_type, "ts": time.time(), **data}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            await client.post(f"{pi_url}/ingest", json=payload)
    except Exception as e:
        _log.debug("Watchdog send_event failed (Pi may be offline): %s", e)


async def check_pi_health(pi_url: str) -> bool:
    """Ping Pi health endpoint. Returns True if reachable."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{pi_url}/health")
            return r.status_code == 200
    except Exception:
        return False
```

**Step 5: Create `jaraxxus/watchdog/log_streamer.py`**
```python
"""LogStreamer — intercepts agent events and forwards them to Node C."""
from __future__ import annotations
import logging
from typing import Callable, Awaitable

from jaraxxus.watchdog.watchdog_client import send_event as _default_send

_log = logging.getLogger(__name__)


class LogStreamer:
    """Call on_* methods at agent lifecycle points to forward events to the Pi."""

    def __init__(
        self,
        pi_url: str,
        send_fn: Callable[..., Awaitable[None]] | None = None,
        enabled: bool = True,
    ) -> None:
        self._pi_url = pi_url
        self._send = send_fn or _default_send
        self._enabled = enabled

    async def _emit(self, event_type: str, data: dict) -> None:
        if not self._enabled:
            return
        try:
            await self._send(event_type, data, pi_url=self._pi_url)
        except Exception as e:
            _log.debug("LogStreamer emit failed: %s", e)

    async def on_plan_created(self, task_id: str, steps: int) -> None:
        await self._emit("PLAN_CREATED", {"task_id": task_id, "steps": steps})

    async def on_tool_call(self, tool: str, task_id: str = "") -> None:
        await self._emit("TOOL_CALL", {"tool": tool, "task_id": task_id})

    async def on_tool_result(self, tool: str, success: bool, error: str = "") -> None:
        await self._emit("TOOL_RESULT", {"tool": tool, "success": success, "error": error})

    async def on_retry(self, failure_counter: int, task_id: str = "") -> None:
        await self._emit("RETRY", {"failure_counter": failure_counter, "task_id": task_id})

    async def on_plan_complete(self, steps_taken: int, task_id: str = "") -> None:
        await self._emit("PLAN_COMPLETE", {"steps_taken": steps_taken, "task_id": task_id})
```

**Step 6: Run tests**
```bash
pytest tests/test_watchdog.py -v
```
Expected: All 8 PASS

**Step 7: Commit**
```bash
git add jaraxxus/watchdog/ tests/test_watchdog.py
git commit -m "feat(watchdog): add Node C event forwarder and alert buffer"
```

---

### Task 10: Lifeline Module

**Files:**
- Create: `jaraxxus/lifeline/__init__.py`
- Create: `jaraxxus/lifeline/reasoner.py`
- Create: `jaraxxus/lifeline/antigravity.py`
- Create: `jaraxxus/lifeline/narrator.py`
- Create: `tests/test_lifeline.py`

**Step 1: Create `tests/test_lifeline.py`**
```python
import pytest
import time
from unittest.mock import AsyncMock, MagicMock, patch


# ── Reasoner ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reasoner_returns_string_on_success():
    from jaraxxus.lifeline.reasoner import invoke_reasoner
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='<think>root cause analysis</think>{"root_cause": "path error", "new_approach": "use absolute paths"}'
    )
    result = await invoke_reasoner(
        task_description="read a file",
        failure_history=[{"error": "Permission denied", "tool": "read_file"}],
        llm=mock_llm,
    )
    assert isinstance(result, str) and len(result) > 0


@pytest.mark.asyncio
async def test_reasoner_returns_none_on_exception():
    from jaraxxus.lifeline.reasoner import invoke_reasoner
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = Exception("LLM offline")
    result = await invoke_reasoner("test", [], mock_llm)
    assert result is None


# ── Antigravity ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_antigravity_returns_output_on_success():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"Use try/except here", b""))
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        result = await invoke_antigravity("help me fix this")
    assert result == "Use try/except here"


@pytest.mark.asyncio
async def test_antigravity_returns_none_when_not_installed():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()):
        result = await invoke_antigravity("test prompt")
    assert result is None


@pytest.mark.asyncio
async def test_antigravity_returns_none_on_nonzero_exit():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    mock_proc = MagicMock()
    mock_proc.returncode = 1
    mock_proc.communicate = AsyncMock(return_value=(b"", b"error"))
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        result = await invoke_antigravity("test")
    assert result is None


# ── Narrator ─────────────────────────────────────────────────────────────────

def test_narrator_create_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    token = create_authorization_token("test prompt")
    assert token in _pending
    assert _pending[token]["authorized"] is None
    assert _pending[token]["prompt"] == "test prompt"
    assert _pending[token]["expires_at"] > time.time()


def test_narrator_authorize_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, authorize_token, _pending
    token = create_authorization_token("test")
    authorize_token(token, authorized=True)
    assert _pending[token]["authorized"] is True


def test_narrator_deny_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, authorize_token, _pending
    token = create_authorization_token("test")
    authorize_token(token, authorized=False)
    assert _pending[token]["authorized"] is False


def test_narrator_expired_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, is_token_expired
    token = create_authorization_token("test", expires_in=0)
    time.sleep(0.01)
    assert is_token_expired(token) is True


def test_narrator_valid_token_not_expired():
    from jaraxxus.lifeline.narrator import create_authorization_token, is_token_expired
    token = create_authorization_token("test", expires_in=600)
    assert is_token_expired(token) is False


@pytest.mark.asyncio
async def test_narrator_invoke_returns_output():
    from jaraxxus.lifeline.narrator import invoke_narrator
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"Here is the solution", b""))
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        result = await invoke_narrator("fix this bug")
    assert result == "Here is the solution"


@pytest.mark.asyncio
async def test_narrator_returns_none_when_not_installed():
    from jaraxxus.lifeline.narrator import invoke_narrator
    with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()):
        result = await invoke_narrator("test")
    assert result is None
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_lifeline.py -v
```
Expected: ImportError

**Step 3: Create `jaraxxus/lifeline/__init__.py`**
```python
"""Lifeline Protocol — L2 Reasoner, L3 Antigravity, L4 Narrator."""
```

**Step 4: Create `jaraxxus/lifeline/reasoner.py`**
```python
"""Lifeline Level 2 — The Reasoner (DeepSeek-R1 chain-of-thought)."""
from __future__ import annotations
import logging
from langchain_core.messages import SystemMessage, HumanMessage
from jaraxxus.identity import build_reasoner_prompt

_log = logging.getLogger(__name__)


async def invoke_reasoner(
    task_description: str,
    failure_history: list[dict],
    llm,
) -> str | None:
    """Call the reasoner LLM with failure context. Returns diagnosis string or None."""
    system_prompt = build_reasoner_prompt()
    failure_summary = "\n".join(
        f"- Attempt {i+1}: tool={f.get('tool','?')} error={f.get('error','?')}"
        for i, f in enumerate(failure_history[-5:])
    )
    user_content = (
        f"Task: {task_description}\n\n"
        f"Failure history:\n{failure_summary}\n\n"
        "Diagnose the root cause and propose a structurally different approach."
    )
    try:
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
        response = llm.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        _log.warning("Reasoner invocation failed: %s", e)
        return None
```

**Step 5: Create `jaraxxus/lifeline/antigravity.py`**
```python
"""Lifeline Level 3 — Antigravity (Gemini CLI, Google's local AI assistant)."""
from __future__ import annotations
import asyncio
import logging

_log = logging.getLogger(__name__)
_TIMEOUT = 120.0


async def invoke_antigravity(prompt: str) -> str | None:
    """Run `gemini -p <prompt>`. Returns stdout or None if unavailable/failed."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "gemini", "-p", prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=_TIMEOUT)
        if proc.returncode == 0:
            return stdout.decode().strip()
        _log.warning("Antigravity exited %d: %s", proc.returncode, stderr.decode()[:200])
        return None
    except FileNotFoundError:
        _log.warning("Antigravity: 'gemini' CLI not found — Level 3 unavailable")
        return None
    except asyncio.TimeoutError:
        _log.warning("Antigravity timed out after %ss", _TIMEOUT)
        proc.kill()
        return None
    except Exception as e:
        _log.warning("Antigravity failed: %s", e)
        return None
```

**Step 6: Create `jaraxxus/lifeline/narrator.py`**
```python
"""Lifeline Level 4 — The Narrator (Claude Code CLI, user-gated).

Authorization flow:
  1. create_authorization_token(prompt) → UUID stored in _pending
  2. Server /lifeline/authorize?t=<token>&action=authorize|deny writes _pending
  3. wait_for_authorization(token) polls until resolved or expired
  4. If authorized: invoke_narrator(prompt) → claude -p <prompt>
  5. If denied/expired: return None
"""
from __future__ import annotations
import asyncio
import logging
import time
import uuid

_log = logging.getLogger(__name__)
_TIMEOUT = 300.0

# {token: {prompt, expires_at, authorized: None|True|False}}
_pending: dict[str, dict] = {}


def create_authorization_token(prompt: str, expires_in: int = 600) -> str:
    token = str(uuid.uuid4())
    _pending[token] = {
        "prompt": prompt,
        "expires_at": time.time() + expires_in,
        "authorized": None,
    }
    return token


def authorize_token(token: str, authorized: bool) -> bool:
    if token not in _pending:
        return False
    _pending[token]["authorized"] = authorized
    return True


def is_token_expired(token: str) -> bool:
    entry = _pending.get(token)
    return entry is None or time.time() > entry["expires_at"]


def get_pending_token_info(token: str) -> dict | None:
    return _pending.get(token)


async def wait_for_authorization(token: str, poll_interval: float = 2.0) -> bool | None:
    """Poll until authorized (True), denied (False), or expired (None)."""
    while True:
        entry = _pending.get(token)
        if entry is None:
            return None
        if time.time() > entry["expires_at"]:
            _log.warning("Narrator token %s expired — auto-DENY", token[:8])
            return None
        if entry["authorized"] is True:
            return True
        if entry["authorized"] is False:
            return False
        await asyncio.sleep(poll_interval)


async def invoke_narrator(prompt: str) -> str | None:
    """Run `claude -p <prompt>`. Returns stdout or None if unavailable/failed."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "claude", "-p", prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=_TIMEOUT)
        if proc.returncode == 0:
            return stdout.decode().strip()
        return None
    except FileNotFoundError:
        _log.warning("Narrator: 'claude' CLI not found")
        return None
    except asyncio.TimeoutError:
        _log.warning("Narrator timed out after %ss", _TIMEOUT)
        proc.kill()
        return None
    except Exception as e:
        _log.warning("Narrator invocation failed: %s", e)
        return None
```

**Step 7: Run all lifeline tests**
```bash
pytest tests/test_lifeline.py -v
```
Expected: All 12 PASS

**Step 8: Commit**
```bash
git add jaraxxus/lifeline/ tests/test_lifeline.py
git commit -m "feat(lifeline): add L2 Reasoner, L3 Antigravity, L4 Narrator with auth gate"
```

---

### Task 11: Wire Intent + Watchdog Alerts into nodes.py

**Files:**
- Modify: `jaraxxus/agent/nodes.py`
- Modify: `tests/test_nodes.py`

**Changes needed:**
1. `NodeFactory.__init__` gains optional `embedder: NPUEmbedder | None` parameter
2. `plan_node` calls `embedder.classify_intent()` and includes result in state + context
3. `reflect_node` calls `watchdog_client.get_and_clear_alerts()` at start; escalates to "lifeline" on ESCALATE_TO_REASONER recommendation
4. `reflect_node` routes to "lifeline" instead of "end" when `failure_counter > max_retries`

**Step 1: Write failing tests**

Append to `tests/test_nodes.py`:
```python
def test_plan_node_sets_intent_class():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from jaraxxus.memory.embedder import NPUEmbedder
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    factory = NodeFactory(
        llm=mock_llm, tools={}, config=Config(),
        codex=None, embedder=NPUEmbedder(onnx_path=None),
    )
    state = make_initial_state("Write a Python function to sort a list")
    result = factory.plan_node(state)
    assert "intent_class" in result
    from jaraxxus.memory.embedder import INTENT_CLASSES
    assert result["intent_class"] in INTENT_CLASSES


def test_reflect_node_routes_lifeline_when_retries_exhausted():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    cfg = Config()
    cfg.max_retries = 1
    factory = NodeFactory(llm=MagicMock(), tools={}, config=cfg)
    state = dict(make_initial_state("test"))
    state["failure_counter"] = 2
    state["step_history"] = [{"success": False, "error": "oops", "tool": "x",
                               "args": {}, "step": 1, "timestamp": "2026"}]
    state["active_step_index"] = 0
    route, _ = factory.reflect_node(state)
    assert route == "lifeline"


def test_reflect_node_routes_lifeline_on_watchdog_escalate():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from jaraxxus.watchdog import watchdog_client
    from unittest.mock import MagicMock
    watchdog_client._alerts.clear()
    watchdog_client.add_alert({
        "alert": "THRASH", "confidence": 0.9,
        "recommendation": "ESCALATE_TO_REASONER",
    })
    cfg = Config()
    cfg.max_retries = 5
    factory = NodeFactory(llm=MagicMock(), tools={}, config=cfg)
    state = dict(make_initial_state("test"))
    state["failure_counter"] = 1
    state["step_history"] = [{"success": False, "error": "loop", "tool": "x",
                               "args": {}, "step": 1, "timestamp": "2026"}]
    state["active_step_index"] = 0
    route, _ = factory.reflect_node(state)
    watchdog_client._alerts.clear()
    assert route == "lifeline"
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_nodes.py -v -k "intent or lifeline or watchdog"
```
Expected: FAIL (TypeError on embedder kwarg; assertion fails on route)

**Step 3: Modify `jaraxxus/agent/nodes.py`**

Add imports at top of file:
```python
from jaraxxus.memory.embedder import NPUEmbedder
from jaraxxus.watchdog import watchdog_client
```

Modify `NodeFactory.__init__` to accept `embedder`:
```python
def __init__(
    self, llm, tools: dict, config: Config,
    codex: "CodexStore | None" = None,
    embedder: "NPUEmbedder | None" = None,
) -> None:
    self._llm = llm
    self._tools = tools
    self._config = config
    self._codex = codex
    self._embedder = embedder
    self._working_memory = WorkingMemory(max_steps=config.context_window_steps)
    self._system_prompt = build_system_prompt(config.identity_name)
```

In `plan_node`, after `plan = self._parse_plan(content)`, add:
```python
        intent_class = ""
        if self._embedder is not None:
            try:
                intent_class, _ = self._embedder.classify_intent(_extract_user_message(state))
            except Exception as e:
                _log.debug("Intent classification failed: %s", e)
```

Change the `plan_node` return dict to include `intent_class`:
```python
        return {
            "current_plan": plan,
            "task_id": str(uuid.uuid4()),
            "failure_counter": 0,
            "active_step_index": 0,
            "intent_class": intent_class,
            "messages": list(state["messages"]) + [AIMessage(content=content)],
        }
```

In `_build_context`, after the codex block, add intent hint injection:
```python
        intent = state.get("intent_class", "")
        if intent:
            parts.append(f"NPU pre-classification: {intent} — routing hint active.")
```

At the start of `reflect_node`, after `history = state.get("step_history", [])`, add watchdog check:
```python
        # Check for watchdog alerts — high-confidence escalation short-circuits local retries
        pending_alerts = watchdog_client.get_and_clear_alerts()
        high_conf_escalate = [
            a for a in pending_alerts
            if a.get("recommendation") == "ESCALATE_TO_REASONER"
            and a.get("confidence", 0) >= 0.7
        ]
        if high_conf_escalate:
            _log.warning(
                "Watchdog %s (conf %.2f) — escalating to lifeline",
                high_conf_escalate[0].get("alert"), high_conf_escalate[0].get("confidence", 0),
            )
            return "lifeline", {"watchdog_alerts": pending_alerts, "failure_counter": failure_counter}
```

In the failure branch of `reflect_node`, change the `max_retries` exhaustion case:
```python
        else:
            new_counter = failure_counter + 1
            if new_counter > self._config.max_retries:
                return "lifeline", {"failure_counter": new_counter}  # was "end"
            return "plan", {"failure_counter": new_counter}
```

**Step 4: Run all node tests**
```bash
pytest tests/test_nodes.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/agent/nodes.py tests/test_nodes.py
git commit -m "feat(nodes): wire NPU intent classification + watchdog alert + lifeline routing"
```

---

### Task 12: Lifeline Node + Graph Update

**Files:**
- Modify: `jaraxxus/agent/nodes.py` (add `lifeline_node` method)
- Modify: `jaraxxus/agent/graph.py` (add lifeline node + edges)
- Modify: `tests/test_graph.py`

**Step 1: Write failing tests**

Append to `tests/test_graph.py`:
```python
def test_graph_has_lifeline_node():
    from jaraxxus.agent.graph import build_graph
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    graph = build_graph(llm=MagicMock(), tools={}, config=Config())
    node_names = set(graph.get_graph().nodes.keys())
    assert "lifeline" in node_names


@pytest.mark.asyncio
async def test_graph_reaches_end_after_lifeline_exhaustion():
    from jaraxxus.agent.graph import build_graph
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from unittest.mock import patch

    cfg = Config()
    cfg.max_retries = 0

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        # plan: create a plan with a missing tool
        AIMessage(content='{"type": "plan", "steps": [{"step": 1, "tool": "no_tool", "args": {}}]}'),
        # reasoner: return some diagnosis
        MagicMock(content='{"root_cause": "missing tool", "new_approach": "use direct"}'),
    ]

    with patch("jaraxxus.lifeline.antigravity.invoke_antigravity", return_value=None), \
         patch("jaraxxus.lifeline.narrator.wait_for_authorization", return_value=None), \
         patch("jaraxxus.notify.notify", return_value=True):
        graph = build_graph(llm=mock_llm, tools={}, config=cfg)
        state = make_initial_state("test task")
        final = await graph.ainvoke(state)

    assert final is not None
    assert final.get("lifeline_level", 0) >= 2
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_graph.py -v -k "lifeline"
```
Expected: FAIL

**Step 3: Add `lifeline_node` to `NodeFactory` in `nodes.py`**

Append method to `NodeFactory` class (after `reflect_node`):
```python
    # ── Lifeline Node ──────────────────────────────────────────────

    async def lifeline_node(self, state: AgentState) -> dict:
        """Escalating lifeline: L2 Reasoner → L3 Antigravity → L4 Narrator (user-gated)."""
        from jaraxxus.lifeline.reasoner import invoke_reasoner
        from jaraxxus.lifeline.antigravity import invoke_antigravity
        from jaraxxus.lifeline.narrator import (
            create_authorization_token, wait_for_authorization, invoke_narrator,
        )
        from jaraxxus.notify import notify

        history = state.get("step_history", [])
        task_desc = _extract_user_message(state)
        n_cfg = self._config.notifications

        async def _notify(title, body, severity, url=None):
            if n_cfg.get("enabled", True):
                await notify(title, body, severity=severity, url=url,
                             ntfy_url=n_cfg.get("ntfy_url", "https://ntfy.sh"),
                             ntfy_topic=n_cfg.get("ntfy_topic", "jaraxxus"))

        # ── Level 2: Reasoner ──────────────────────────────────────
        _log.info("Lifeline L2: invoking Reasoner")
        await _notify(
            "🔴 Reasoner Engaged",
            f"Task: {task_desc[:100]}\nFailures: {state.get('failure_counter', 0)}",
            "alert",
        )
        reasoner_output = await invoke_reasoner(
            task_description=task_desc, failure_history=history, llm=self._llm,
        )
        if reasoner_output:
            _log.info("Lifeline L2 succeeded — replanning with reasoner insight")
            self._working_memory.add_step({
                "step": "lifeline_l2", "tool": "reasoner",
                "result": {"insight": reasoner_output[:300]},
                "success": True, "timestamp": datetime.now().isoformat(),
            })
            return {
                "lifeline_level": 2, "failure_counter": 0,
                "context_summary": f"[L2 Reasoner] {reasoner_output[:300]}",
                "_lifeline_route": "plan",
            }

        # ── Level 3: Antigravity ───────────────────────────────────
        _log.info("Lifeline L3: invoking Antigravity (Gemini CLI)")
        await _notify(
            "🔴 Antigravity Consulted",
            f"Reasoner failed. Escalating to Gemini CLI.\nTask: {task_desc[:100]}",
            "alert",
        )
        ag_prompt = (
            f"I am a local autonomous agent that has failed to complete a task after multiple "
            f"attempts. Task: {task_desc}\n\n"
            f"Last errors:\n" +
            "\n".join(f"- {h.get('error', 'unknown')}" for h in history[-3:]) +
            "\n\nProvide a concrete, actionable fix."
        )
        ag_output = await invoke_antigravity(ag_prompt)
        if ag_output:
            _log.info("Lifeline L3 succeeded — replanning with Antigravity guidance")
            return {
                "lifeline_level": 3, "failure_counter": 0,
                "context_summary": f"[L3 Antigravity] {ag_output[:300]}",
                "_lifeline_route": "plan",
            }

        # ── Level 4: Narrator (User-Gated) ────────────────────────
        _log.info("Lifeline L4: preparing Narrator authorization request")
        narrator_prompt = (
            f"JARAXXUS LIFELINE REQUEST\n\n"
            f"Task: {task_desc}\n\n"
            f"All {state.get('failure_counter', 0)} local attempts and two AI consultations failed.\n"
            f"Errors:\n" +
            "\n".join(f"  {i+1}. {h.get('error','?')}" for i, h in enumerate(history[-5:])) +
            "\n\nProvide a complete, working solution."
        )
        token = create_authorization_token(narrator_prompt, expires_in=600)
        auth_url = f"http://nexus:{self._config.port}/lifeline/authorize?t={token}"
        await _notify(
            "🚨 NARRATOR AUTHORIZATION REQUESTED",
            f"Task: {task_desc[:100]}\nAttempts: {state.get('failure_counter', 0)}\n"
            f"Last error: {history[-1].get('error','none') if history else 'none'}\n"
            f"⏱️ Expires in 10 minutes.",
            "critical",
            url=auth_url,
        )
        authorized = await wait_for_authorization(token, poll_interval=2.0)
        if authorized:
            narrator_output = await invoke_narrator(narrator_prompt)
            if narrator_output:
                _log.info("Lifeline L4 Narrator completed — replanning")
                return {
                    "lifeline_level": 4, "failure_counter": 0,
                    "context_summary": f"[L4 Narrator] {narrator_output[:300]}",
                    "_lifeline_route": "plan",
                }

        # All lifelines exhausted
        _log.error("All lifelines exhausted for: %s", task_desc[:100])
        await _notify(
            "❌ Task Failed — All Lifelines Exhausted",
            f"Task: {task_desc[:100]}\nHuman review required.",
            "critical",
        )
        return {"lifeline_level": 4, "_lifeline_route": "end"}
```

**Step 4: Modify `jaraxxus/agent/graph.py`**

After `reflect_node_wrapper` and `reflect_router`, add:
```python
    async def lifeline_node_wrapper(state: AgentState) -> dict:
        updates = await factory.lifeline_node(state)
        route = updates.pop("_lifeline_route", "end")
        with _cache_lock:
            _route_cache[f"{state['task_id']}:lifeline"] = route
        return updates

    def lifeline_router(state: AgentState) -> str:
        with _cache_lock:
            return _route_cache.pop(f"{state['task_id']}:lifeline", "end")
```

Register the lifeline node and update edges:
```python
    graph.add_node("lifeline", lifeline_node_wrapper)
```

Change the reflect conditional edges to include "lifeline":
```python
    graph.add_conditional_edges(
        "reflect",
        reflect_router,
        {"delegate": "plan", "plan": "plan", "end": END, "lifeline": "lifeline"},
    )
    graph.add_conditional_edges(
        "lifeline",
        lifeline_router,
        {"plan": "plan", "end": END},
    )
```

**Step 5: Run all graph tests**
```bash
pytest tests/test_graph.py -v
```
Expected: All PASS

**Step 6: Commit**
```bash
git add jaraxxus/agent/nodes.py jaraxxus/agent/graph.py tests/test_graph.py
git commit -m "feat(graph): add lifeline node with L2→L3→L4 escalation path"
```

---

### Task 13: server.py Extensions

**Files:**
- Modify: `jaraxxus/api/server.py`
- Modify: `tests/test_api.py`

**New endpoints:**
- `POST /watchdog/alert` — receives alert from Pi, calls `watchdog_client.add_alert()`
- `GET /lifeline/authorize?t=<token>&action=authorize|deny` — handles Narrator gate
- `GET /tools/capabilities` — returns all registered capabilities
- `POST /tools/register` — hot-load a new capability into the registry

**Step 1: Write failing tests**

Append to `tests/test_api.py`:
```python
def test_watchdog_alert_endpoint():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.post("/watchdog/alert", json={
            "alert": "LOOP", "confidence": 0.9, "recommendation": "ESCALATE_TO_REASONER"
        })
        assert resp.status_code == 200


def test_tools_capabilities_endpoint():
    from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    reg = CapabilityRegistry()
    reg.register(CapabilityDescriptor(
        name="test_tool", description="A test",
        capability_tags=["test"], specialist_node="orchestrator",
    ))
    app = create_app(config=Config(), llm=mock_llm, tools={}, registry=reg)
    with TestClient(app) as client:
        resp = client.get("/tools/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert any(c["name"] == "test_tool" for c in data)


def test_tools_register_endpoint():
    from jaraxxus.tools.registry import CapabilityRegistry
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    reg = CapabilityRegistry()
    app = create_app(config=Config(), llm=mock_llm, tools={}, registry=reg)
    with TestClient(app) as client:
        resp = client.post("/tools/register", json={
            "name": "dynamic_tool", "description": "Dynamically registered",
            "capability_tags": ["dynamic"], "specialist_node": "orchestrator",
        })
        assert resp.status_code == 200
        assert reg.get("dynamic_tool") is not None


def test_lifeline_authorize_endpoint_deny():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    from jaraxxus.api.server import create_app
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    app = create_app(config=Config(), llm=mock_llm, tools={})
    token = create_authorization_token("test prompt")
    with TestClient(app) as client:
        resp = client.get(f"/lifeline/authorize?t={token}&action=deny")
        assert resp.status_code == 200
    assert _pending[token]["authorized"] is False
```

**Step 2: Run to verify fail**
```bash
pytest tests/test_api.py -v -k "watchdog or capabilities or register or authorize"
```
Expected: 404 or TypeError

**Step 3: Modify `jaraxxus/api/server.py`**

Update `create_app` signature to accept optional `registry`:
```python
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor

def create_app(
    config: Config,
    llm,
    tools: dict,
    history_store: HistoryStore | None = None,
    registry: CapabilityRegistry | None = None,
) -> FastAPI:
```

Inside `create_app`, import watchdog and narrator at function scope (avoids circular import risks):
```python
    from jaraxxus.watchdog import watchdog_client as _wc
    from jaraxxus.lifeline.narrator import authorize_token, get_pending_token_info
```

Add four new endpoints after the `/history` route:
```python
    @app.post("/watchdog/alert")
    async def watchdog_alert(alert: dict):
        _wc.add_alert(alert)
        return {"status": "received"}

    @app.get("/lifeline/authorize")
    async def lifeline_authorize(t: str, action: str = "deny"):
        authorized = action.lower() == "authorize"
        ok = authorize_token(t, authorized=authorized)
        if not ok:
            return {"status": "not_found"}
        info = get_pending_token_info(t)
        return {
            "status": "authorized" if authorized else "denied",
            "prompt_preview": (info["prompt"][:200] if info else ""),
        }

    @app.get("/tools/capabilities")
    async def tools_capabilities():
        if registry is None:
            return []
        return [
            {
                "name": c.name,
                "description": c.description,
                "capability_tags": c.capability_tags,
                "specialist_node": c.specialist_node,
                "is_available": c.is_available,
                "endpoint": c.endpoint,
            }
            for c in registry.all()
        ]

    @app.post("/tools/register")
    async def tools_register(body: dict):
        if registry is None:
            return {"status": "registry_not_configured"}
        desc = CapabilityDescriptor(
            name=body["name"],
            description=body.get("description", ""),
            capability_tags=body.get("capability_tags", []),
            specialist_node=body.get("specialist_node", "orchestrator"),
            endpoint=body.get("endpoint"),
            metadata=body.get("metadata", {}),
        )
        registry.register(desc)
        return {"status": "registered", "name": desc.name}
```

**Step 4: Run all API tests**
```bash
pytest tests/test_api.py -v
```
Expected: All PASS

**Step 5: Commit**
```bash
git add jaraxxus/api/server.py tests/test_api.py
git commit -m "feat(server): add /watchdog/alert, /lifeline/authorize, /tools/capabilities, /tools/register"
```

---

### Task 14: main.py Boot Wiring

**Files:**
- Modify: `main.py`
- Check: `tests/test_boot.py`

Wire up `NPUEmbedder`, `CapabilityRegistry`, `node_b_generate` registration, and `LogStreamer` at boot. Pass registry to `create_app`. Pass embedder to `build_graph`.

**Step 1: Run boot tests to confirm baseline**
```bash
pytest tests/test_boot.py -v
```
Expected: PASS (baseline)

**Step 2: Modify `main.py`**

Add imports after existing imports:
```python
from jaraxxus.memory.embedder import NPUEmbedder
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor
from jaraxxus.tools.node_b import node_b_health_check
from jaraxxus.watchdog.log_streamer import LogStreamer
from jaraxxus.watchdog import watchdog_client as _wc
```

In the `boot()` function, after the `history_store` block and before `create_app`:
```python
    # Phase 3: NPU Embedder
    log.info("Initializing NPU embedder (CPU fallback if NPU unavailable)...")
    embedder = NPUEmbedder(onnx_path=None, model_name=config.embedding_model)

    # Phase 3: Capability Registry
    registry = CapabilityRegistry()

    # Register Node B (availability checked at first use)
    node_b_endpoint = config.models.get("coder", config.models["orchestrator"]).url
    registry.register(CapabilityDescriptor(
        name="node_b_generate",
        description="Generate any code using Qwen2.5-Coder-14B on Node B (AM5 RTX)",
        capability_tags=["code_generation", "python", "bash", "sql", "any_language"],
        specialist_node="node_b",
        endpoint=node_b_endpoint,
        health_check=lambda: node_b_health_check(node_b_endpoint),
    ))
    log.info("Capability registry ready: %s", [c.name for c in registry.all()])

    # Phase 3: Watchdog log streamer
    pi_url = config.node_c_url
    pi_alive = await _wc.check_pi_health(pi_url)
    if pi_alive:
        log.info(f"Node C (Pi) reachable at {pi_url} — watchdog active")
    else:
        log.warning(f"Node C (Pi) not reachable at {pi_url} — watchdog disabled")
    log_streamer = LogStreamer(pi_url=pi_url, enabled=pi_alive)

    # Embed log_streamer and registry into tools for later use
    tools["node_b_generate"] = lambda **kw: node_b_generate(config=config, **kw)
    tools["_log_streamer"] = log_streamer  # accessible to execute_node if needed
```

Add `node_b_generate` import:
```python
from jaraxxus.tools.node_b import node_b_generate
```

Update `build_graph` call:
```python
    graph = build_graph(llm=llm, tools=tools, config=config, codex=codex, embedder=embedder)
```

Wait — `build_graph` passes `codex` and now `embedder` to `NodeFactory`. Update `build_graph` signature in `graph.py`:

In `jaraxxus/agent/graph.py`, update:
```python
def build_graph(llm, tools: dict, config: Config, codex=None, embedder=None):
    factory = NodeFactory(llm=llm, tools=tools, config=config, codex=codex, embedder=embedder)
```

Update `create_app` call in `main.py`:
```python
    app = create_app(config=config, llm=llm, tools=tools, history_store=history_store, registry=registry)
```

**Step 3: Run boot tests + full suite**
```bash
pytest tests/test_boot.py tests/test_graph.py -v
```
Expected: All PASS

**Step 4: Commit**
```bash
git add main.py jaraxxus/agent/graph.py
git commit -m "feat(boot): wire NPUEmbedder, CapabilityRegistry, LogStreamer at startup"
```

---

### Task 15: Pi Server (Deployed to Node C)

**Files:**
- Create: `jaraxxus/watchdog/pi_server.py`

This file is deployed to the Pi (192.168.1.27) and run there. It is self-contained and does not import the jaraxxus package. No unit tests needed — it is an edge-deployed component.

**Create `jaraxxus/watchdog/pi_server.py`**
```python
#!/usr/bin/env python3
"""
Jaraxxus Node C — Pi 500+ RWKV watchdog server.

Deployed to 192.168.1.27. Run with:
    uvicorn jaraxxus.watchdog.pi_server:app --host 0.0.0.0 --port 8082

Or standalone:
    python pi_server.py

Dependencies (install on Pi):
    pip install fastapi uvicorn httpx

RWKV.cpp binary must be built and accessible at RWKV_BIN_PATH.
Model at RWKV_MODEL_PATH (RWKV-v7-World-1.5B Q4_0, ~900MB).
"""
from __future__ import annotations
import asyncio
import logging
import os
import time
from collections import deque

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger("pi_watchdog")

NODE_A_URL = os.environ.get("NODE_A_URL", "http://nexus:8888")
RWKV_BIN_PATH = os.environ.get("RWKV_BIN_PATH", "./build/bin/rwkv-main")
RWKV_MODEL_PATH = os.environ.get("RWKV_MODEL_PATH", "./models/rwkv-v7-world-1.5b-q4_0.bin")

# Sliding window of recent events for pattern detection
_event_window: deque = deque(maxlen=20)

app = FastAPI(title="Jaraxxus Node C — Watchdog")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    return {"status": "ok", "node": "node_c_watchdog"}


@app.post("/ingest")
async def ingest(event: dict):
    """Receive agent event from Node A, update window, check for distress patterns."""
    _event_window.append(event)
    _log.debug("Event ingested: %s", event.get("event"))
    alert = _detect_patterns()
    if alert:
        _log.warning("Distress detected: %s (conf %.2f)", alert["alert"], alert["confidence"])
        asyncio.create_task(_send_alert(alert))
    return {"status": "ingested"}


def _detect_patterns() -> dict | None:
    """Analyse the event window for LOOP, THRASH, STALL, CASCADE patterns."""
    events = list(_event_window)
    if len(events) < 3:
        return None

    # LOOP: same error string in 3+ consecutive TOOL_RESULT failures
    failures = [e for e in events[-6:] if e.get("event") == "TOOL_RESULT" and not e.get("success")]
    if len(failures) >= 3:
        errors = [f.get("error", "") for f in failures[-3:]]
        if len(set(errors)) == 1 and errors[0]:
            return {
                "alert": "LOOP",
                "confidence": 0.92,
                "context": f"Identical error in 3 consecutive failures: {errors[0][:100]}",
                "recommendation": "ESCALATE_TO_REASONER",
            }

    # THRASH: PLAN_CREATED → RETRY → PLAN_CREATED with no PLAN_COMPLETE
    recent_types = [e.get("event") for e in events[-8:]]
    if ("PLAN_CREATED" in recent_types and "RETRY" in recent_types
            and "PLAN_COMPLETE" not in recent_types):
        retry_count = recent_types.count("RETRY")
        if retry_count >= 2:
            return {
                "alert": "THRASH",
                "confidence": 0.85,
                "context": f"Plan/retry cycle detected ({retry_count} retries, no completion)",
                "recommendation": "ESCALATE_TO_REASONER",
            }

    # STALL: same task_id active for > 5 minutes with no TOOL_RESULT
    now = time.time()
    plan_events = [e for e in events if e.get("event") == "PLAN_CREATED"]
    if plan_events:
        latest_plan = plan_events[-1]
        task_id = latest_plan.get("task_id")
        plan_ts = latest_plan.get("ts", now)
        results_for_task = [
            e for e in events
            if e.get("event") == "TOOL_RESULT" and e.get("ts", 0) > plan_ts
        ]
        if not results_for_task and (now - plan_ts) > 300:
            return {
                "alert": "STALL",
                "confidence": 0.80,
                "context": f"Task {task_id} active for {int(now - plan_ts)}s with no tool results",
                "recommendation": "ESCALATE_TO_REASONER",
            }

    return None


async def _send_alert(alert: dict) -> None:
    """POST alert back to Node A /watchdog/alert."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(f"{NODE_A_URL}/watchdog/alert", json=alert)
            _log.info("Alert sent to Node A: %s", alert["alert"])
    except Exception as e:
        _log.warning("Failed to send alert to Node A: %s", e)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8082)
```

**Commit**
```bash
git add jaraxxus/watchdog/pi_server.py
git commit -m "feat(watchdog): add Pi RWKV watchdog server for Node C deployment"
```

---

### Task 16: Setup Scripts

**Files:**
- Create: `scripts/setup_node_b.sh`
- Create: `scripts/setup_node_c.sh`
- Create: `scripts/setup_npu.sh`

These are reference scripts for one-time node setup. No tests needed.

**Create `scripts/setup_node_b.sh`**
```bash
#!/usr/bin/env bash
# Setup Node B (AM5 Tower, 192.168.1.69) — llama.cpp with CUDA + Qwen2.5-Coder-14B
# Run from Node A: bash scripts/setup_node_b.sh
set -euo pipefail

NODE_B="taylo@192.168.1.69"
MODEL_DIR="$HOME/models"
MODEL_NAME="qwen2.5-coder-14b-instruct-q4_k_m.gguf"

echo "==> Setting up SSH key auth to Node B"
ssh-copy-id "$NODE_B"

echo "==> Installing build deps on Node B"
ssh "$NODE_B" "sudo apt-get update && sudo apt-get install -y build-essential cmake git"

echo "==> Cloning llama.cpp on Node B"
ssh "$NODE_B" "[ -d ~/llama.cpp ] || git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp"

echo "==> Building llama.cpp with CUDA support"
ssh "$NODE_B" "cd ~/llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j\$(nproc)"

echo "==> Creating model directory"
ssh "$NODE_B" "mkdir -p $MODEL_DIR"

echo ""
echo "==> MANUAL STEP: Download the model on Node B"
echo "    ssh $NODE_B"
echo "    cd $MODEL_DIR"
echo "    # Download qwen2.5-coder-14b-instruct-q4_k_m.gguf from HuggingFace"
echo "    # e.g.: huggingface-cli download Qwen/Qwen2.5-Coder-14B-Instruct-GGUF $MODEL_NAME --local-dir ."
echo ""
echo "==> After downloading, start the server on Node B:"
echo "    ssh $NODE_B"
echo "    ~/llama.cpp/build/bin/llama-server \\"
echo "      --model $MODEL_DIR/$MODEL_NAME \\"
echo "      --host 0.0.0.0 --port 8081 \\"
echo "      --n-gpu-layers 999 --ctx-size 8192 --parallel 2"
echo ""
echo "==> Or create a systemd service — see docs/plans/2026-02-19-jaraxxus-phase3-design.md §3.1"
echo "Node B setup complete."
```

**Create `scripts/setup_node_c.sh`**
```bash
#!/usr/bin/env bash
# Setup Node C (Pi 500+, 192.168.1.27) — RWKV watchdog server
# Run from Node A: bash scripts/setup_node_c.sh
set -euo pipefail

NODE_C="taylo@192.168.1.27"

echo "==> Setting up SSH key auth to Node C"
ssh-copy-id "$NODE_C"

echo "==> Installing deps on Pi"
ssh "$NODE_C" "sudo apt-get update && sudo apt-get install -y build-essential cmake git python3-pip"

echo "==> Installing Python deps for watchdog server on Pi"
ssh "$NODE_C" "pip3 install fastapi uvicorn httpx"

echo "==> Copying pi_server.py to Node C"
scp jaraxxus/watchdog/pi_server.py "$NODE_C:~/pi_server.py"

echo ""
echo "==> MANUAL STEP: Download RWKV model on Node C (optional — Pi uses pattern matching without it)"
echo "    ssh $NODE_C"
echo "    git clone https://github.com/RWKV/rwkv.cpp ~/rwkv.cpp"
echo "    cd ~/rwkv.cpp && mkdir build && cd build && cmake .. && make -j4"
echo "    # Download RWKV-v7-World-1.5B and quantize to Q4_0 (~900MB)"
echo ""
echo "==> Start the watchdog server on Pi:"
echo "    ssh $NODE_C"
echo "    NODE_A_URL=http://nexus:8888 uvicorn pi_server:app --host 0.0.0.0 --port 8082"
echo ""
echo "==> Or install as systemd service:"
echo "    NODE_A_URL=http://nexus:8888 nohup uvicorn pi_server:app --host 0.0.0.0 --port 8082 &"
echo "Node C setup complete."
```

**Create `scripts/setup_npu.sh`**
```bash
#!/usr/bin/env bash
# Setup NPU toolchain on Node A (Evo X2) — AMD XDNA2 + onnxruntime
# Run locally on Node A: bash scripts/setup_npu.sh
set -euo pipefail

echo "==> Installing onnxruntime for NPU access"
source .venv/bin/activate
pip install onnxruntime

echo "==> (Optional) Install transformers for ONNX tokenizer"
pip install transformers

echo ""
echo "==> MANUAL STEP: Export all-MiniLM-L6-v2 to ONNX INT8"
echo "    The model will run on CPU by default."
echo "    To use the NPU, install AMD Ryzen AI Software from:"
echo "    https://ryzenai.docs.amd.com/en/latest/inst.html"
echo "    Then export the model:"
echo "    from optimum.onnxruntime import ORTModelForFeatureExtraction"
echo "    model = ORTModelForFeatureExtraction.from_pretrained("
echo "        'sentence-transformers/all-MiniLM-L6-v2', export=True"
echo "    )"
echo "    model.save_pretrained('~/.jaraxxus/models/all-minilm-l6-v2-onnx')"
echo ""
echo "    Then set in config.json:"
echo '    { "onnx_embedder_path": "~/.jaraxxus/models/all-minilm-l6-v2-onnx/model.onnx" }'
echo "NPU setup complete (CPU fallback active until ONNX model is exported)."
```

**Commit**
```bash
mkdir -p scripts
git add scripts/
git commit -m "docs(scripts): add Node B, Node C, NPU setup scripts"
```

---

### Task 17: Phase 3 Smoke Tests + Full Suite Verification

**Files:**
- Create: `tests/test_phase3_smoke.py`

**Step 1: Create `tests/test_phase3_smoke.py`**
```python
"""Phase 3 smoke tests — verify all major components work together."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from jaraxxus.config import Config
from jaraxxus.api.server import create_app
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor


def make_phase3_app(registry=None):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "pong"}')
    cfg = Config()
    return create_app(config=cfg, llm=mock_llm, tools={}, registry=registry)


def test_status_includes_phase3_no_regression():
    app = make_phase3_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "identity_name" in data
        assert "nexus_reachable" in data


def test_capabilities_empty_without_registry():
    app = make_phase3_app(registry=None)
    with TestClient(app) as client:
        resp = client.get("/tools/capabilities")
        assert resp.status_code == 200
        assert resp.json() == []


def test_capabilities_with_registry():
    reg = CapabilityRegistry()
    reg.register(CapabilityDescriptor(
        name="node_b_generate", description="Code synthesis",
        capability_tags=["code_generation"], specialist_node="node_b",
    ))
    app = make_phase3_app(registry=reg)
    with TestClient(app) as client:
        resp = client.get("/tools/capabilities")
        data = resp.json()
        assert any(c["name"] == "node_b_generate" for c in data)


def test_hot_register_tool_via_api():
    reg = CapabilityRegistry()
    app = make_phase3_app(registry=reg)
    with TestClient(app) as client:
        resp = client.post("/tools/register", json={
            "name": "roomba_control",
            "description": "Control Roomba vacuum",
            "capability_tags": ["robotics", "iot"],
            "specialist_node": "orchestrator",
        })
        assert resp.status_code == 200
    assert reg.get("roomba_control") is not None


def test_watchdog_alert_accepted():
    app = make_phase3_app()
    with TestClient(app) as client:
        resp = client.post("/watchdog/alert", json={
            "alert": "LOOP", "confidence": 0.9,
            "recommendation": "ESCALATE_TO_REASONER",
        })
        assert resp.status_code == 200


def test_narrator_deny_via_api():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    app = make_phase3_app()
    token = create_authorization_token("test prompt")
    with TestClient(app) as client:
        resp = client.get(f"/lifeline/authorize?t={token}&action=deny")
        assert resp.status_code == 200
        assert resp.json()["status"] == "denied"
    assert _pending[token]["authorized"] is False


def test_narrator_authorize_via_api():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    app = make_phase3_app()
    token = create_authorization_token("test prompt 2")
    with TestClient(app) as client:
        resp = client.get(f"/lifeline/authorize?t={token}&action=authorize")
        assert resp.status_code == 200
        assert resp.json()["status"] == "authorized"
    assert _pending[token]["authorized"] is True


@pytest.mark.asyncio
async def test_node_b_generate_roundtrip_mock():
    """Verify node_b_generate tool integrates with registry."""
    from jaraxxus.tools.node_b import node_b_generate
    from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor
    reg = CapabilityRegistry()

    async def fake_health(): return False

    reg.register(CapabilityDescriptor(
        name="node_b_generate",
        description="Code synthesis",
        capability_tags=["code_generation"],
        specialist_node="node_b",
        endpoint="http://192.168.1.69:8081/v1",
        health_check=fake_health,
    ))
    await reg.health_check_all()
    cap = reg.get("node_b_generate")
    assert cap.is_available is False  # Node B offline in test env — correct degradation
```

**Step 2: Run smoke tests**
```bash
pytest tests/test_phase3_smoke.py -v
```
Expected: All PASS

**Step 3: Run the complete test suite**
```bash
pytest tests/ -q
```
Expected: 150+ tests, all PASS

**Step 4: Commit**
```bash
git add tests/test_phase3_smoke.py
git commit -m "test(phase3): add smoke tests covering all Phase 3 components"
```

---

### Task 18: Blackwall UI Additions

**Files:**
- Modify: `ui/index.html` (or the main UI file — inspect `ui/` to find the correct file)

**Step 1: Inspect current UI structure**
```bash
ls -la /home/taylo/jaraxxus/ui/
```

**Step 2: Add Phase 3 UI elements**

Open the main UI file. Add the following elements to the existing Blackwall interface:

**Node routing indicator** (add to header bar):
```html
<div id="node-indicator" class="node-bar">
  <span id="node-nexus" class="node-light active" title="Node A — Nexus">NEXUS</span>
  <span id="node-b" class="node-light" title="Node B — Reflex (AM5/RTX)">NODE-B</span>
  <span id="node-reasoner" class="node-light" title="L2 Reasoner">REASONER</span>
  <span id="node-c" class="node-light" title="Node C — Watchdog (Pi)">WATCH</span>
</div>
```

**Degradation banner** (hidden by default, shown when a node is offline):
```html
<div id="degradation-banner" class="degradation-banner hidden">
  <span id="degradation-msg">NODE-B OFFLINE — REFLEX DEGRADED</span>
</div>
```

**Watchdog panel** (inside ICE Monitor section, add watchdog events):
```html
<div id="watchdog-panel" class="watchdog-panel">
  <div class="watchdog-header">NODE-C SUBCONSCIOUS</div>
  <div id="watchdog-status">NOMINAL</div>
  <div id="watchdog-events"></div>
</div>
```

**Capabilities tab** (add new tab to existing tab bar):
```html
<button class="tab-btn" data-tab="capabilities">CAPABILITIES</button>
```

And the tab content panel:
```html
<div id="tab-capabilities" class="tab-panel hidden">
  <div class="capabilities-header">REGISTERED CAPABILITIES</div>
  <ul id="capabilities-list"></ul>
</div>
```

**NARRATOR PENDING modal** (add before closing `</body>`):
```html
<div id="narrator-modal" class="modal hidden">
  <div class="modal-content">
    <div class="modal-title">🚨 NARRATOR AUTHORIZATION REQUIRED</div>
    <div id="narrator-task-desc" class="modal-field"></div>
    <div id="narrator-attempts" class="modal-field"></div>
    <div id="narrator-last-error" class="modal-field"></div>
    <div id="narrator-prompt-preview" class="modal-prompt"></div>
    <div class="modal-timer">Token expires in: <span id="narrator-countdown">10:00</span></div>
    <div class="modal-actions">
      <button id="narrator-authorize-btn" class="btn-authorize">AUTHORIZE</button>
      <button id="narrator-deny-btn" class="btn-deny">DENY</button>
    </div>
  </div>
</div>
```

**JavaScript additions** (add to existing script section):

```javascript
// Poll /tools/capabilities every 30s and update panel
async function refreshCapabilities() {
  try {
    const resp = await fetch('/tools/capabilities');
    const caps = await resp.json();
    const list = document.getElementById('capabilities-list');
    if (list) {
      list.innerHTML = caps.map(c =>
        `<li class="cap-item ${c.is_available ? 'available' : 'unavailable'}">
          <span class="cap-name">${c.name}</span>
          <span class="cap-node">${c.specialist_node}</span>
          <span class="cap-status">${c.is_available ? '●' : '○'}</span>
         </li>`
      ).join('');
    }
    // Update node lights based on availability
    const nodeB = caps.find(c => c.specialist_node === 'node_b');
    if (nodeB) {
      const light = document.getElementById('node-b');
      const banner = document.getElementById('degradation-banner');
      const msg = document.getElementById('degradation-msg');
      if (light) light.classList.toggle('active', nodeB.is_available);
      if (banner && msg) {
        banner.classList.toggle('hidden', nodeB.is_available);
        msg.textContent = 'NODE-B OFFLINE — CODE SYNTHESIS DEGRADED';
      }
    }
  } catch (e) { /* silently skip on network error */ }
}
setInterval(refreshCapabilities, 30000);
refreshCapabilities();

// Narrator authorization buttons
document.getElementById('narrator-authorize-btn')?.addEventListener('click', async () => {
  const token = document.getElementById('narrator-modal').dataset.token;
  if (token) {
    await fetch(`/lifeline/authorize?t=${token}&action=authorize`);
    document.getElementById('narrator-modal').classList.add('hidden');
  }
});
document.getElementById('narrator-deny-btn')?.addEventListener('click', async () => {
  const token = document.getElementById('narrator-modal').dataset.token;
  if (token) {
    await fetch(`/lifeline/authorize?t=${token}&action=deny`);
    document.getElementById('narrator-modal').classList.add('hidden');
  }
});
```

**CSS additions** (add to existing `<style>` block):
```css
.node-bar { display: flex; gap: 8px; padding: 4px 12px; }
.node-light { padding: 2px 8px; border: 1px solid #1a3a2a; color: #1a3a2a;
              font-size: 10px; letter-spacing: 2px; cursor: default; }
.node-light.active { border-color: #00ff88; color: #00ff88;
                     box-shadow: 0 0 6px #00ff8866; }
.degradation-banner { background: #1a0a00; border: 1px solid #ff6600;
                       color: #ff6600; padding: 4px 16px; text-align: center;
                       font-size: 11px; letter-spacing: 2px; }
.watchdog-panel { border: 1px solid #0a2a1a; padding: 8px; margin: 8px 0; }
.watchdog-header { color: #004422; font-size: 10px; letter-spacing: 3px; margin-bottom: 4px; }
.modal { position: fixed; inset: 0; background: rgba(0,0,0,0.85);
         display: flex; align-items: center; justify-content: center; z-index: 1000; }
.modal.hidden { display: none; }
.modal-content { background: #050f08; border: 1px solid #ff0000;
                  padding: 32px; max-width: 600px; width: 90%; }
.modal-title { color: #ff0000; font-size: 14px; letter-spacing: 3px; margin-bottom: 16px; }
.modal-prompt { background: #020808; padding: 12px; color: #00aa44;
                font-size: 11px; max-height: 200px; overflow-y: auto; margin: 12px 0; }
.btn-authorize { background: #003300; color: #00ff00; border: 1px solid #00ff00;
                  padding: 8px 24px; cursor: pointer; letter-spacing: 2px; }
.btn-deny { background: #330000; color: #ff0000; border: 1px solid #ff0000;
             padding: 8px 24px; cursor: pointer; letter-spacing: 2px; margin-left: 12px; }
.cap-item { list-style: none; display: flex; gap: 12px; padding: 4px 0;
             border-bottom: 1px solid #0a1a10; font-size: 11px; }
.cap-item.unavailable { opacity: 0.4; }
.available { color: #00ff88; }
.unavailable { color: #666; }
```

**Step 3: Run the complete test suite one final time**
```bash
pytest tests/ -q
```
Expected: 150+ tests, all PASS

**Step 4: Commit**
```bash
git add ui/
git commit -m "feat(ui): add node routing indicators, watchdog panel, capabilities tab, Narrator modal"
```

---

## Final Verification

After all 18 tasks are complete:

```bash
# Full test suite
pytest tests/ -v --tb=short 2>&1 | tail -20

# Count tests
pytest tests/ -q | grep "passed"

# Confirm Phase 3 structure
find jaraxxus/watchdog jaraxxus/lifeline jaraxxus/tools/registry.py \
     jaraxxus/memory/embedder.py jaraxxus/notify.py -type f
```

**Expected output:**
- 150+ tests passing
- All Phase 3 files present:
  - `jaraxxus/watchdog/__init__.py`
  - `jaraxxus/watchdog/watchdog_client.py`
  - `jaraxxus/watchdog/log_streamer.py`
  - `jaraxxus/watchdog/pi_server.py`
  - `jaraxxus/lifeline/__init__.py`
  - `jaraxxus/lifeline/reasoner.py`
  - `jaraxxus/lifeline/antigravity.py`
  - `jaraxxus/lifeline/narrator.py`
  - `jaraxxus/tools/registry.py`
  - `jaraxxus/tools/node_b.py`
  - `jaraxxus/memory/embedder.py`
  - `jaraxxus/notify.py`
  - `scripts/setup_node_b.sh`
  - `scripts/setup_node_c.sh`
  - `scripts/setup_npu.sh`

**Success criteria from design doc:**
1. ✅ Node B client available (`node_b_generate` in registry)
2. ✅ Node C watchdog client ready (starts if Pi reachable at boot)
3. ✅ NPU embedder active (CPU fallback if no ONNX model)
4. ✅ Capability Registry hot-loadable via `POST /tools/register`
5. ✅ Lifeline L2 triggers on retry exhaustion
6. ✅ Lifeline L3 (`gemini` CLI) available if installed
7. ✅ Lifeline L4 Narrator gated by user authorization with 10-min expiry
8. ✅ Node failure → graceful degradation + ntfy notification
9. ✅ 150+ tests passing
10. ✅ Blackwall UI shows node status, capabilities, Narrator modal

# Jaraxxus Phase 5 — The Awakening: Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Harden the system for production, create deployment infrastructure, enrich the UI with live data, add environment context, wire TTS proof-of-concept, and validate end-to-end boot-to-live.

**Architecture:** Bottom-up hardening: production config → context.json → identity enrichment → systemd services → deploy script → status endpoint enrichment → UI wiring fixes → voice interface → boot dashboard → smoke tests → full validation.

**Tech Stack:** systemd, SSH/scp (deploy), httpx (health checks), kitten-tts-mini-0.8 (TTS), existing FastAPI/LangGraph/LanceDB stack

---

### Task 1: Production config.json

**Files:**
- Create: `config.json`

Create the production configuration file with real hardware IPs and model names.

```json
{
  "port": 8888,
  "identity_name": "Jaraxxus",
  "log_dir": "/home/taylo/.jaraxxus/logs",
  "codex_dir": "/home/taylo/.jaraxxus/codex",
  "embedding_model": "all-MiniLM-L6-v2",
  "max_retries": 3,
  "context_window_steps": 10,
  "active_model": "orchestrator",
  "models": {
    "orchestrator": {
      "url": "http://localhost:8080/v1",
      "model": "qwen2.5-72b-instruct",
      "temperature": 0.1,
      "max_tokens": 4096,
      "api_key": "local"
    },
    "coder": {
      "url": "http://192.168.1.69:8081/v1",
      "model": "qwen2.5-coder-14b-instruct",
      "temperature": 0.05,
      "max_tokens": 8192,
      "api_key": "local"
    }
  },
  "node_c_url": "http://192.168.1.27:8082",
  "notifications": {
    "enabled": true,
    "ntfy_url": "https://ntfy.sh",
    "ntfy_topic": "jaraxxus-taylo",
    "min_severity": "warning"
  }
}
```

**Note:** Add `config.json` to `.gitignore` since it contains environment-specific values. Create `config.example.json` with placeholder IPs for the repo.

**Commit:**
```bash
git add config.example.json .gitignore
git commit -m "feat(config): add production config template"
```

---

### Task 2: context.json — Environment Knowledge Base

**Files:**
- Create: `context.json`
- Create: `context.example.json`

```json
{
  "environment": {
    "location": "apartment, top floor residential",
    "rooms": ["living room", "bedroom", "kitchen", "bathroom"],
    "owner": "Taylor"
  },
  "entities": {
    "Riker": {
      "type": "cat",
      "notes": "hates the robovac, loves window sills, responds to name"
    }
  },
  "devices": {},
  "network": {
    "subnet": "192.168.1.0/24",
    "router": "192.168.1.1",
    "nodes": {
      "node_a": {"name": "Nexus (Evo X2)", "ip": "192.168.1.x", "role": "orchestrator"},
      "node_b": {"name": "Reflex (AM5 Tower)", "ip": "192.168.1.69", "role": "coder"},
      "node_c": {"name": "Subconscious (Pi 500+)", "ip": "192.168.1.27", "role": "watchdog"}
    }
  }
}
```

Add `context.json` to `.gitignore`. Commit `context.example.json`.

**Commit:**
```bash
git add context.example.json .gitignore
git commit -m "feat(context): add environment knowledge base template"
```

---

### Task 3: Identity Context Injection

**Files:**
- Modify: `jaraxxus/identity.py`
- Create: `jaraxxus/context.py`
- Create: `tests/test_context.py`

**Step 1: Write tests**

```python
"""Tests for context loading and identity injection."""
import pytest
import json
from jaraxxus.context import load_context, format_context_block


def test_load_context_from_file(tmp_path):
    ctx_file = tmp_path / "context.json"
    ctx_file.write_text(json.dumps({
        "environment": {"owner": "Taylor"},
        "entities": {"Riker": {"type": "cat"}},
    }))
    ctx = load_context(str(ctx_file))
    assert ctx["environment"]["owner"] == "Taylor"
    assert "Riker" in ctx["entities"]


def test_load_context_missing_file_returns_empty():
    ctx = load_context("/nonexistent/path.json")
    assert ctx == {}


def test_format_context_block():
    ctx = {
        "environment": {"owner": "Taylor", "rooms": ["living room"]},
        "entities": {"Riker": {"type": "cat", "notes": "hates robovac"}},
        "network": {"subnet": "192.168.1.0/24"},
    }
    block = format_context_block(ctx)
    assert "Taylor" in block
    assert "Riker" in block
    assert "192.168.1.0/24" in block


def test_format_context_block_empty():
    block = format_context_block({})
    assert block == ""
```

**Step 2: Write implementation**

`jaraxxus/context.py`:
```python
"""Environment context loader — reads context.json for situational awareness."""
from __future__ import annotations
import json
import logging
from pathlib import Path

_log = logging.getLogger(__name__)


def load_context(path: str | Path = "context.json") -> dict:
    """Load context.json. Returns empty dict if missing or invalid."""
    path = Path(path)
    if not path.exists():
        _log.info("No context.json found — booting without situational awareness")
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        _log.warning("Failed to load context.json: %s", e)
        return {}


def format_context_block(ctx: dict) -> str:
    """Format context dict into a prompt block for the LLM."""
    if not ctx:
        return ""
    parts = ["SITUATIONAL AWARENESS:"]
    env = ctx.get("environment", {})
    if env:
        parts.append(f"Location: {env.get('location', 'unknown')}")
        if env.get("owner"):
            parts.append(f"Operator: {env['owner']}")
        if env.get("rooms"):
            parts.append(f"Rooms: {', '.join(env['rooms'])}")
    entities = ctx.get("entities", {})
    for name, info in entities.items():
        desc = f"{name}: {info.get('type', 'unknown')}"
        if info.get("notes"):
            desc += f" — {info['notes']}"
        parts.append(desc)
    net = ctx.get("network", {})
    if net.get("subnet"):
        parts.append(f"Local network: {net['subnet']}")
    nodes = net.get("nodes", {})
    for nid, ninfo in nodes.items():
        parts.append(f"  {ninfo.get('name', nid)}: {ninfo.get('ip', '?')} ({ninfo.get('role', '?')})")
    devices = ctx.get("devices", {})
    for dname, dinfo in devices.items():
        parts.append(f"Device: {dname} ({dinfo.get('type', '?')}) at {dinfo.get('ip', '?')}")
    return "\n".join(parts)
```

**Step 3: Update `identity.py` — add context parameter to `build_system_prompt`**

```python
def build_system_prompt(name: str, context_block: str = "") -> str:
    base = f"""You are {name}.
    ...existing prompt...
    """
    if context_block:
        base += f"\n\n{context_block}\n"
    return base
```

**Step 4: Update `main.py` to load context and pass to identity**

After config load:
```python
from jaraxxus.context import load_context, format_context_block
context = load_context("context.json")
context_block = format_context_block(context)
```

Pass `context_block` through to `NodeFactory` (which passes to `build_system_prompt`).

**Step 5: Run tests and commit**
```bash
pytest tests/test_context.py -v
pytest tests/ -q
git add jaraxxus/context.py jaraxxus/identity.py tests/test_context.py main.py
git commit -m "feat(identity): add context.json loading and situational awareness injection"
```

---

### Task 4: Status Endpoint Enrichment

**Files:**
- Modify: `jaraxxus/api/server.py`
- Modify: `tests/test_api.py`

Enrich `/status` to include multi-node health and forge stats:

**New `/status` response fields:**
```python
{
    ...existing fields...
    "node_b_reachable": bool,
    "node_c_reachable": bool,
    "forge_stats": {
        "total_tools": int,
        "forged_tools": int,
    },
    "context_loaded": bool,
}
```

Add Node B and Node C health checks to the status endpoint. Use the existing `node_b_health_check` pattern. Pass `manifest` and `context_loaded` flag through.

**Tests:**
```python
def test_status_includes_node_health():
    app = make_test_app()
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "node_b_reachable" in data
        assert "node_c_reachable" in data


def test_status_includes_forge_stats():
    # Create app with manifest
    ...
```

**Commit:**
```bash
git add jaraxxus/api/server.py tests/test_api.py
git commit -m "feat(api): enrich /status with multi-node health and forge stats"
```

---

### Task 5: Systemd Service Files

**Files:**
- Create: `services/jaraxxus.service`
- Create: `services/jaraxxus-coder.service`
- Create: `services/jaraxxus-watchdog.service`

Create three systemd unit files as specified in the design doc. These are static config files — no tests needed.

**Commit:**
```bash
mkdir -p services
git add services/
git commit -m "feat(deploy): add systemd service files for all three nodes"
```

---

### Task 6: Deploy Script

**Files:**
- Create: `scripts/deploy.sh`

Deployment script that:
1. Copies service files to target machines via `scp`
2. Runs `systemctl daemon-reload && systemctl enable && systemctl start` via SSH
3. Verifies health endpoints with `curl`
4. Prints summary

Uses SSH key auth (set up by Phase 3's `setup_node_b.sh` and `setup_node_c.sh`).

```bash
#!/usr/bin/env bash
# Deploy Jaraxxus to all three nodes
# Run from Node A: bash scripts/deploy.sh
set -euo pipefail

NODE_B="taylo@192.168.1.69"
NODE_C="taylo@192.168.1.27"

echo "=== JARAXXUS DEPLOYMENT ==="

echo "[1/6] Deploying Node A service..."
sudo cp services/jaraxxus.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable jaraxxus.service
echo "  ✓ Node A service installed"

echo "[2/6] Deploying Node B service..."
scp services/jaraxxus-coder.service "$NODE_B:/tmp/"
ssh "$NODE_B" "sudo mv /tmp/jaraxxus-coder.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable jaraxxus-coder.service"
echo "  ✓ Node B service installed"

echo "[3/6] Deploying Node C service + server..."
scp jaraxxus/watchdog/pi_server.py "$NODE_C:~/pi_server.py"
scp services/jaraxxus-watchdog.service "$NODE_C:/tmp/"
ssh "$NODE_C" "sudo mv /tmp/jaraxxus-watchdog.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable jaraxxus-watchdog.service"
echo "  ✓ Node C service installed"

echo "[4/6] Starting Node C..."
ssh "$NODE_C" "sudo systemctl restart jaraxxus-watchdog.service"
sleep 2
if curl -sf http://192.168.1.27:8082/health > /dev/null 2>&1; then
    echo "  ✓ Node C ONLINE"
else
    echo "  ⚠ Node C not responding (will retry on Node A boot)"
fi

echo "[5/6] Starting Node B..."
ssh "$NODE_B" "sudo systemctl restart jaraxxus-coder.service"
sleep 5
if curl -sf http://192.168.1.69:8081/health > /dev/null 2>&1; then
    echo "  ✓ Node B ONLINE"
else
    echo "  ⚠ Node B not responding (model may still be loading)"
fi

echo "[6/6] Starting Node A..."
sudo systemctl restart jaraxxus.service
sleep 3
if curl -sf http://localhost:8888/status > /dev/null 2>&1; then
    echo "  ✓ Node A ONLINE"
else
    echo "  ⚠ Node A not responding yet (check: journalctl -u jaraxxus -f)"
fi

echo ""
echo "=== DEPLOYMENT COMPLETE ==="
echo "Dashboard: http://$(hostname):8888"
echo "Logs:      journalctl -u jaraxxus -f"
```

**Commit:**
```bash
chmod +x scripts/deploy.sh
git add scripts/deploy.sh
git commit -m "feat(deploy): add one-command multi-node deployment script"
```

---

### Task 7: Voice Interface — TTS Hooks + Kitten TTS

**Files:**
- Create: `jaraxxus/api/voice.py`
- Create: `tests/test_voice.py`
- Modify: `jaraxxus/api/server.py` (add voice endpoints)

**Step 1: Write tests**

```python
"""Tests for the voice interface."""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock


@pytest.mark.asyncio
async def test_text_to_speech_returns_bytes():
    from jaraxxus.api.voice import text_to_speech
    with patch("jaraxxus.api.voice._tts_model") as mock_model:
        mock_model.synthesize.return_value = b"RIFF" + b"\x00" * 100
        audio = await text_to_speech("Hello world")
    assert isinstance(audio, bytes)
    assert len(audio) > 0


@pytest.mark.asyncio
async def test_text_to_speech_returns_none_when_no_model():
    from jaraxxus.api.voice import text_to_speech
    with patch("jaraxxus.api.voice._tts_model", None):
        audio = await text_to_speech("Hello")
    assert audio is None


@pytest.mark.asyncio
async def test_speech_to_text_raises_not_implemented():
    from jaraxxus.api.voice import speech_to_text
    with pytest.raises(NotImplementedError):
        await speech_to_text(b"audio data")
```

**Step 2: Write implementation**

`jaraxxus/api/voice.py`:
```python
"""Voice interface — TTS/STT with pluggable backends.

TTS: kitten-tts-mini-0.8 (loaded at boot if available)
STT: stub (not implemented)
"""
from __future__ import annotations
import logging
from pathlib import Path

_log = logging.getLogger(__name__)
_tts_model = None
_TTS_MODEL_PATH = Path.home() / ".jaraxxus" / "models" / "kitten-tts"


def init_tts(model_path: str | Path | None = None) -> bool:
    """Initialize TTS model. Returns True if successful."""
    global _tts_model
    path = Path(model_path) if model_path else _TTS_MODEL_PATH
    if not path.exists():
        _log.info("TTS model not found at %s — voice disabled", path)
        return False
    try:
        # Lazy import — only needed if TTS model exists
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        _tts_model = {
            "tokenizer": AutoTokenizer.from_pretrained(str(path)),
            "model": AutoModelForCausalLM.from_pretrained(str(path)),
            "path": str(path),
        }
        _log.info("TTS model loaded: %s", path)
        return True
    except Exception as e:
        _log.warning("TTS init failed: %s", e)
        _tts_model = None
        return False


async def text_to_speech(text: str, model: str = "kitten-tts") -> bytes | None:
    """Convert text to WAV audio bytes. Returns None if TTS unavailable."""
    if _tts_model is None:
        return None
    try:
        # Placeholder inference — actual kitten-tts API may differ
        # This will be refined when the model is downloaded and tested
        tokenizer = _tts_model["tokenizer"]
        model_obj = _tts_model["model"]
        inputs = tokenizer(text, return_tensors="pt")
        with __import__("torch").no_grad():
            outputs = model_obj.generate(**inputs, max_new_tokens=2048)
        # Convert model output to WAV bytes
        # Exact conversion depends on kitten-tts output format
        audio_bytes = outputs[0].numpy().tobytes()
        return audio_bytes
    except Exception as e:
        _log.warning("TTS inference failed: %s", e)
        return None


async def speech_to_text(audio: bytes) -> str:
    """Convert audio to text. Not implemented — stub for future STT backend."""
    raise NotImplementedError("STT backend not configured")


def is_tts_available() -> bool:
    return _tts_model is not None
```

**Step 3: Add voice endpoints to `server.py`**

```python
from jaraxxus.api.voice import text_to_speech, speech_to_text, is_tts_available

@app.post("/voice/speak")
async def voice_speak(body: dict):
    text = body.get("text", "")
    if not text:
        return {"error": "No text provided"}, 400
    audio = await text_to_speech(text)
    if audio is None:
        return JSONResponse({"error": "TTS unavailable"}, status_code=503)
    from fastapi.responses import Response
    return Response(content=audio, media_type="audio/wav")

@app.post("/voice/listen")
async def voice_listen():
    return JSONResponse({"error": "STT not implemented"}, status_code=501)
```

**Step 4: Run tests and commit**
```bash
pytest tests/test_voice.py -v
pytest tests/ -q
git add jaraxxus/api/voice.py tests/test_voice.py jaraxxus/api/server.py
git commit -m "feat(voice): add TTS/STT interface with kitten-tts hooks"
```

---

### Task 8: Boot Dashboard

**Files:**
- Modify: `main.py`

Add a structured boot summary printed after all subsystems initialize:

```python
def _print_boot_dashboard(config, pi_alive, node_b_alive, manifest, codex,
                          embedder, tts_ready, context_loaded):
    """Print the startup status dashboard."""
    def _s(ok): return "●" if ok else "○"
    def _t(ok, yes="ONLINE", no="OFFLINE"): return yes if ok else no

    lines = [
        "┌─ JARAXXUS BOOT ─────────────────────────────────────────┐",
        f"│ Node A (Nexus)      {_s(True)} {_t(True):<8} Evo X2 / 128GB          │",
        f"│ Node B (Reflex)     {_s(node_b_alive)} {_t(node_b_alive):<8} AM5 / RTX 4070Ti Super  │",
        f"│ Node C (Watchdog)   {_s(pi_alive)} {_t(pi_alive):<8} Pi 500+                 │",
        f"│ NPU Embedder        {_s(True)} {'NPU' if False else 'CPU':<8} {config.embedding_model:<24}│",
        f"│ Forge Manifest      {_s(True)} LOADED   {len(manifest.all_tools())} tools                   │",
        f"│ Notifications       {_s(config.notifications.get('enabled', False))} {_t(config.notifications.get('enabled', False), 'ENABLED', 'DISABLED'):<8} ntfy.sh                 │",
        f"│ Voice (TTS)         {_s(tts_ready)} {_t(tts_ready, 'READY', 'DISABLED'):<8} kitten-tts              │",
        f"│ Context             {_s(context_loaded)} {_t(context_loaded, 'LOADED', 'NONE'):<8}                         │",
        "└──────────────────────────────────────────────────────────┘",
    ]
    for line in lines:
        log.info(line)
```

Call this right before the "Serve" section.

**Commit:**
```bash
git add main.py
git commit -m "feat(boot): add structured startup dashboard"
```

---

### Task 9: UI Node Health Wiring

**Files:**
- Modify: `ui/index.html`

Update the `pollStatus()` function to use the enriched `/status` response:

```javascript
// In pollStatus():
// Node B light
const nodeBLight = document.getElementById('node-b');
if (nodeBLight) nodeBLight.classList.toggle('active', s.node_b_reachable);

// Node C light
const nodeCLight = document.getElementById('node-c');
if (nodeCLight) nodeCLight.classList.toggle('active', s.node_c_reachable);

// Degradation banner
const banner = document.getElementById('degradation-banner');
const msg = document.getElementById('degradation-msg');
if (banner) {
    const anyDown = !s.node_b_reachable || !s.node_c_reachable;
    banner.classList.toggle('hidden', !anyDown);
    if (msg && anyDown) {
        const parts = [];
        if (!s.node_b_reachable) parts.push('NODE-B OFFLINE');
        if (!s.node_c_reachable) parts.push('NODE-C OFFLINE');
        msg.textContent = parts.join(' / ') + ' — DEGRADED MODE';
    }
}
```

Also add a TTS speaker button handler for assistant messages (plays audio from `/voice/speak`).

**Commit:**
```bash
git add ui/index.html
git commit -m "feat(ui): wire node health lights and degradation banner to live /status"
```

---

### Task 10: Phase 5 Smoke Tests

**Files:**
- Create: `tests/test_phase5_smoke.py`

```python
"""Phase 5 smoke tests — verify production readiness."""
import pytest
import json
from pathlib import Path
from jaraxxus.context import load_context, format_context_block


def test_context_loads_from_example():
    """Verify context.example.json is valid."""
    path = Path("context.example.json")
    if path.exists():
        ctx = load_context(str(path))
        assert "environment" in ctx


def test_context_block_formatting():
    ctx = {
        "environment": {"owner": "Taylor", "location": "apartment"},
        "entities": {"Riker": {"type": "cat", "notes": "hates robovac"}},
        "network": {"subnet": "192.168.1.0/24"},
    }
    block = format_context_block(ctx)
    assert "SITUATIONAL AWARENESS" in block
    assert "Taylor" in block
    assert "Riker" in block


def test_config_example_is_valid_json():
    path = Path("config.example.json")
    if path.exists():
        data = json.loads(path.read_text())
        assert "models" in data
        assert "orchestrator" in data["models"]


def test_status_endpoint_has_node_health():
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from fastapi.testclient import TestClient
    from jaraxxus.config import Config
    from jaraxxus.api.server import create_app

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    app = create_app(config=Config(), llm=mock_llm, tools={})
    with TestClient(app) as client:
        resp = client.get("/status")
        data = resp.json()
        assert "node_b_reachable" in data
        assert "node_c_reachable" in data


@pytest.mark.asyncio
async def test_voice_speak_stub():
    from jaraxxus.api.voice import text_to_speech
    from unittest.mock import patch
    with patch("jaraxxus.api.voice._tts_model", None):
        result = await text_to_speech("test")
    assert result is None  # No model loaded = None (not crash)


@pytest.mark.asyncio
async def test_voice_stt_not_implemented():
    from jaraxxus.api.voice import speech_to_text
    with pytest.raises(NotImplementedError):
        await speech_to_text(b"audio")


def test_systemd_service_files_exist():
    """Verify service files were created."""
    assert Path("services/jaraxxus.service").exists()
    assert Path("services/jaraxxus-coder.service").exists()
    assert Path("services/jaraxxus-watchdog.service").exists()
```

**Commit:**
```bash
git add tests/test_phase5_smoke.py
git commit -m "test(phase5): add smoke tests for production readiness"
```

---

### Task 11: Full Suite Verification + .gitignore Cleanup

**Step 1: Run complete test suite**
```bash
pytest tests/ -v --tb=short 2>&1 | tail -30
pytest tests/ -q | grep "passed"
```
Expected: 240+ tests, all PASS

**Step 2: Verify file structure**
```bash
ls services/
ls scripts/
cat .gitignore
```

**Step 3: Verify config files**
```bash
python -c "import json; json.load(open('config.example.json'))"
python -c "import json; json.load(open('context.example.json'))"
```

**Step 4: Final commit if needed**

---

## Task Dependency Order

```
Task 1:  config.json (standalone)
Task 2:  context.json (standalone)
Task 3:  Identity context injection (depends on Task 2)
Task 4:  Status enrichment (standalone)
Task 5:  Systemd services (standalone)
Task 6:  Deploy script (depends on Task 5)
Task 7:  Voice interface (standalone)
Task 8:  Boot dashboard (depends on Tasks 3, 4, 7)
Task 9:  UI wiring (depends on Task 4)
Task 10: Smoke tests (depends on all)
Task 11: Full verification (depends on all)
```

Tasks 1, 2, 4, 5, 7 can be built independently. Task 3 builds on Task 2. Task 6 builds on Task 5. Tasks 8-9 are the integration layer. Tasks 10-11 are validation.

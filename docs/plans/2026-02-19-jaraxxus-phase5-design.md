# Jaraxxus Phase 5 — The Awakening: Design Document

**Date:** 2026-02-19
**Scope:** Phase 5 of 5 — System hardening, production config, boot-to-live, UI functional polish, environment context, voice hooks, end-to-end validation
**Hardware target:** Same four-node distributed system (Evo X2 + AM5 Tower + Pi 500+ + Evo X2 NPU)

---

## 1. Overview

Phase 5 takes the fully functional codebase from Phases 1-4 and makes it a living, running system. The code is built — now it needs to boot cleanly on real hardware, talk to real LLMs, display real state in the UI, understand its environment, and provide a proof-of-concept voice interface.

This is not a feature phase. This is the phase where the system wakes up.

**Priority order:** Metal first, then UI, then context, then voice. Each layer is verified before the next is added. Bottom-up hardening — no "demo that crashes."

### What Phase 5 Delivers

- **Production config.json** — real hardware IPs, real model names, real endpoints
- **context.json** — environment knowledge base (apartment layout, known entities, device inventory, network topology)
- **Systemd service files** — Node A, B, C as independent services with `Restart=on-failure`
- **Deploy script** — one-command deployment to all three nodes via SSH
- **Boot sequence hardening** — structured logging, health check summary dashboard, manifest integrity check
- **UI functional polish** — Blackwall UI fully wired to live endpoints (no redesign, just real data)
- **Status endpoint enrichment** — `/status` returns full multi-node health + forge stats
- **Voice interface hooks** — `api/voice.py` with kitten-tts-mini-0.8 TTS backend, STT stub
- **End-to-end validation** — system boots from systemctl, serves real responses, survives restarts

### What Phase 5 Explicitly Does NOT Include

- The Riker Test (first real-world task AFTER Phase 5, not part of it)
- Full STT pipeline (stub only — backend not implemented)
- Image generation
- Real-time audio dialog / VAD
- Knowledge graph / Neo4j (remains deferred)

---

## 2. Production Configuration

### 2.1 config.json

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

### 2.2 context.json — Environment Knowledge Base

Loaded at boot, injected into the system prompt as `SITUATIONAL AWARENESS`.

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

The `devices` field is intentionally sparse — the system discovers and populates devices through the Forge pipeline and network scanning. Known entities (Riker) are seeded so the system has immediate context.

---

## 3. Systemd Services

### 3.1 Node A — `jaraxxus.service`

```ini
[Unit]
Description=Jaraxxus Autonomous Agent — Node A (Nexus)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=taylo
WorkingDirectory=/home/taylo/jaraxxus
ExecStart=/home/taylo/jaraxxus/.venv/bin/python main.py
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

### 3.2 Node B — `jaraxxus-coder.service`

Deployed to 192.168.1.69. Runs llama-server with Qwen2.5-Coder-14B.

```ini
[Unit]
Description=Jaraxxus Coder — Node B (Reflex / llama-server)
After=network-online.target

[Service]
Type=simple
User=taylo
ExecStart=/home/taylo/llama.cpp/build/bin/llama-server \
    --model /home/taylo/models/qwen2.5-coder-14b-instruct-q4_k_m.gguf \
    --host 0.0.0.0 --port 8081 \
    --n-gpu-layers 999 --ctx-size 8192 --parallel 2
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### 3.3 Node C — `jaraxxus-watchdog.service`

Deployed to 192.168.1.27. Runs pi_server.py.

```ini
[Unit]
Description=Jaraxxus Watchdog — Node C (Subconscious / Pi)
After=network-online.target

[Service]
Type=simple
User=taylo
WorkingDirectory=/home/taylo
ExecStart=/usr/bin/python3 -m uvicorn pi_server:app --host 0.0.0.0 --port 8082
Restart=on-failure
RestartSec=5
Environment=NODE_A_URL=http://192.168.1.x:8888
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

### 3.4 No Hard Dependencies

Node A boots and runs even if B and C are offline. Phase 3's resilience matrix handles all degradation paths. The deploy script verifies health after starting each node but does not block.

---

## 4. Deploy Script

`scripts/deploy.sh` — one-command deployment to all three nodes:

1. SSH key setup (if not already done)
2. Copy service files to target machines
3. `systemctl daemon-reload && systemctl enable && systemctl start` on each
4. Health check verification (with timeouts)
5. Print summary table

---

## 5. Boot Sequence Hardening

Updates to `main.py`:

### 5.1 Context Loading

Load `context.json` at boot, merge into identity prompt:

```python
context = load_context("context.json")  # returns dict or empty
```

`identity.py` updated to accept context and inject as `SITUATIONAL AWARENESS` block in the system prompt.

### 5.2 Manifest Integrity

If `manifest.json` is corrupted or missing, fall back to builtins-only manifest silently. Log a warning but don't crash.

### 5.3 Health Check Summary

After all subsystems init, print a structured dashboard:

```
┌─ JARAXXUS BOOT ─────────────────────────────────────────┐
│ Node A (Nexus)      ● ONLINE   Evo X2 / 128GB          │
│ Node B (Reflex)     ● ONLINE   AM5 / RTX 4070Ti Super  │
│ Node C (Watchdog)   ○ OFFLINE  Pi 500+ (degraded)       │
│ NPU Embedder        ● CPU      all-MiniLM-L6-v2         │
│ Codex               ● READY    47 lessons               │
│ Alexandria           ● READY    12 docs cached           │
│ Forge Manifest      ● LOADED   7 tools (2 forged)       │
│ TLS                 ○ DISABLED  no cert.pem found        │
│ Notifications       ● ENABLED  ntfy.sh/jaraxxus-taylo   │
│ Voice (TTS)         ● READY    kitten-tts-mini-0.8      │
│ Voice (STT)         ○ STUB     not configured            │
└──────────────────────────────────────────────────────────┘
```

---

## 6. UI Functional Polish

The Blackwall UI (Phase 1 + Phase 3 additions) gets wired to live data. **No redesign — the existing cyberpunk aesthetic is the canonical design.**

### 6.1 Status Endpoint Enrichment

`/status` response expanded:

```json
{
  "identity_name": "Jaraxxus",
  "port": 8888,
  "nexus_url": "http://localhost:8080/v1",
  "nexus_reachable": true,
  "node_b_reachable": true,
  "node_c_reachable": false,
  "uptime_seconds": 3600,
  "active_model": "orchestrator",
  "model": "qwen2.5-72b-instruct",
  "available_models": ["orchestrator", "coder"],
  "forge_stats": {
    "total_tools": 7,
    "forged_tools": 2,
    "last_forge": "2026-02-19T14:30:00"
  },
  "codex_lessons": 47,
  "alexandria_docs": 12,
  "context_loaded": true,
  "voice_tts": true,
  "voice_stt": false
}
```

### 6.2 UI Wiring

- **Node lights** — poll `/status`, update NEXUS/NODE-B/WATCH lights based on `node_b_reachable` and `node_c_reachable`
- **Degradation banner** — triggers when any `*_reachable` is false
- **Capabilities panel** — already wired from Phase 3, verify with real data
- **Watchdog panel** — verify SSE events render correctly
- **Chat** — verify full SSE streaming with real LLM responses
- **Forge stats** — display total/forged tool counts in a status area

---

## 7. Voice Interface

### 7.1 Architecture

`jaraxxus/api/voice.py` — clean interface with pluggable backends:

```python
async def text_to_speech(text: str, model: str = "kitten-tts") -> bytes:
    """Returns WAV audio bytes."""

async def speech_to_text(audio: bytes) -> str:
    """Returns transcript. Raises NotImplementedError until STT backend is configured."""
    raise NotImplementedError("STT backend not configured")
```

### 7.2 TTS Backend — kitten-tts-mini-0.8

- Model: `KittenML/kitten-tts-mini-0.8` from HuggingFace
- Downloaded to `~/.jaraxxus/models/kitten-tts/`
- Loaded once at boot, inference on CPU (GPU/ROCm optional)
- Output format: WAV audio bytes (16kHz, mono, 16-bit)

### 7.3 Linux Audio Strategy

**The server does NOT play audio.** The API returns WAV bytes. The client (browser UI or mobile app) handles playback via the Web Audio API or `<audio>` element. This completely sidesteps the PulseAudio/PipeWire/ALSA configuration nightmare.

If server-side playback is needed later, use `aplay` (ALSA direct) as the lowest-common-denominator reliable path.

### 7.4 New Endpoints

- `POST /voice/speak` — `{"text": "..."}` → returns `audio/wav` stream
- `POST /voice/listen` — accepts audio upload → returns `{"transcript": "..."}` (stub: 501 Not Implemented)

### 7.5 UI Integration

Add a speaker icon next to assistant messages in the Blackwall UI. Clicking it sends the message text to `/voice/speak` and plays the returned audio via Web Audio API.

---

## 8. New File Structure

```
jaraxxus/
├── api/
│   ├── voice.py              # NEW: TTS/STT interface + kitten-tts backend
│   └── server.py             # MODIFIED: enriched /status, voice endpoints
├── identity.py               # MODIFIED: accepts context, SITUATIONAL AWARENESS block
└── ...existing unchanged...

config.json                   # NEW: production hardware configuration
context.json                  # NEW: environment knowledge base

services/
├── jaraxxus.service          # Node A systemd unit
├── jaraxxus-coder.service    # Node B systemd unit
└── jaraxxus-watchdog.service # Node C systemd unit

scripts/
├── deploy.sh                 # NEW: one-command multi-node deployment
└── ...existing...
```

---

## 9. Success Criteria

1. **`systemctl start jaraxxus`** on Node A → boots cleanly, prints status dashboard, serves on port 8888
2. **Blackwall UI** at `http://nexus:8888` → shows real node status, capabilities populated, chat works with live LLM
3. **Context awareness** — ask "Who is Riker?" → answers correctly from context.json
4. **Degraded mode** — kill Node B → degradation banner appears in UI, notifications sent, system continues
5. **TTS proof-of-concept** — `POST /voice/speak {"text": "I am Jaraxxus"}` → returns playable WAV audio
6. **Full test suite** — 233+ tests pass, no regressions
7. **Restart resilience** — `systemctl restart jaraxxus` → comes back up clean, forged tools restored from manifest, crash context from Pi injected if applicable

---

## 10. Resilience Matrix (Phase 5 additions)

| Scenario | System behavior |
|---|---|
| config.json missing | Boot with defaults (localhost:8080), warn |
| context.json missing | Boot without situational awareness, warn |
| manifest.json corrupted | Fall back to builtins-only, warn |
| TTS model not downloaded | `/voice/speak` returns 503, system continues |
| Node B offline at boot | Degraded mode, UI banner, notification |
| Node C offline at boot | No watchdog, no crash recovery, system continues |
| All nodes online | Full capability — the system is fully awake |

**After Phase 5, the first real-world task is the Riker Test — the capstone that proves the system can chain-discover, chain-forge, and chain-solve across its entire distributed architecture.**

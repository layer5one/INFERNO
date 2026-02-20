# Jaraxxus Phase 3 — The Bicameral Mind: Design Document

**Date:** 2026-02-19
**Scope:** Phase 3 of 5 — Distributed intelligence, watchdog subconscious, NPU sensory layer, evolutionary capability registry, full lifeline protocol
**Hardware target:** Four-node distributed system (Evo X2 + AM5 Tower + Pi 500+ + Evo X2 NPU)

---

## 1. Overview

Phase 3 transforms Jaraxxus from a single-machine agent into a distributed intelligence — a system where the sum of its nodes is multiplicatively greater than its parts. The finger-trap principle applies: the wider the system spreads across nodes, the tighter and more robust its core becomes. Each new component is structural load-bearing, not a dependency chain.

**Core philosophy preserved and strengthened:** Fail, Reflect, Mutate, Retry — now with a subconscious that never sleeps watching for failure patterns, a reflex node that handles code synthesis without burdening the reasoning core, and a sensory NPU layer that classifies intent before the 72B orchestrator even engages.

**Local-first mandate:** Cloud resources (Gemini CLI, Claude Code CLI) exist as emergency lifelines only — invoked when all local intelligence has genuinely failed. The system must degrade gracefully when any node is offline. A meteorite hitting Node B's room leaves Node A operational, slower but alive, and the user notified.

### What Phase 3 Delivers

- **Node B routing** — AM5 tower (RTX 4070Ti Super) handles code synthesis; orchestrator never writes code, only decides and integrates
- **Node C watchdog** — Pi 500+ runs RWKV-v7 continuously, maintaining stateful behavioral awareness, detecting loops/thrash/stall/cascade before they fully materialize
- **NPU sensory layer** — Evo X2's XDNA2 NPU runs Codex embeddings (non-blocking) + fast intent classification (~50ms pre-routing before the 72B model engages)
- **Dynamic Capability Registry** — tools register with semantic descriptions; new capabilities hot-load without restart; the evolutionary hook for Phase 4
- **Full Lifeline Protocol** — four escalation levels from self-correction through Reasoner through Gemini CLI through Claude Code CLI (the last requiring explicit user authorization)
- **Notification system** — ntfy.sh push notifications for node failures, watchdog alerts, lifeline escalations, authorization requests
- **Resilience / graceful degradation** — every node failure is handled with a defined fallback; the system never hard-crashes due to a missing specialist

### What Phase 3 Explicitly Does NOT Include

- Self-modification / writing its own MCP servers (Phase 4)
- Full persona / identity layer development (Phase 5 — but identity.py hooks are extended)
- TTS/STT (Phase 5)
- Knowledge graph / Neo4j (deferred from Phase 2, remains deferred)

---

## 2. Hardware Topology

```
┌─────────────────────────────────────────────────────────────────┐
│                      JARAXXUS NETWORK                           │
│                                                                 │
│  ┌────────────────────────────────────────┐                     │
│  │  NODE A — THE NEXUS          [Evo X2]  │  192.168.1.x        │
│  │  128GB UMA · Ryzen AI MAX+ · ROCm 7.2  │                     │
│  │  ──────────────────────────────────    │                     │
│  │  Orchestrator  qwen2.5-72b   :8080     │ ← planning/reflect  │
│  │  Reasoner      deepseek-r1   :8080     │ ← lifeline level 2  │
│  │  Codex         LanceDB       disk      │ ← lesson memory     │
│  │  HistoryStore  SQLite        disk      │ ← conversation log  │
│  │  ──────────────────────────────────    │                     │
│  │  NPU (XDNA2 · ~40 TOPS)               │                     │
│  │    • Codex embedder (ONNX, INT8)       │ ← non-blocking      │
│  │    • Intent classifier (6 classes)    │ ← ~50ms pre-route   │
│  └──────────────┬─────────────────────────┘                     │
│                 │ LAN · OpenAI-compat API                        │
│  ┌──────────────▼─────────────────────────┐                     │
│  │  NODE B — THE REFLEX        [AM5 Tower]│  192.168.1.69       │
│  │  64GB DDR5 · RTX 4070Ti Super 16GB     │                     │
│  │  CUDA 13.1 · llama.cpp server          │                     │
│  │  qwen2.5-coder-14b-instruct   :8081    │ ← code synthesis    │
│  └────────────────────────────────────────┘                     │
│                                                                 │
│  ┌────────────────────────────────────────┐                     │
│  │  NODE C — THE SUBCONSCIOUS  [Pi 500+]  │  192.168.1.27       │
│  │  BCM2712 · 8GB RAM · ARM               │                     │
│  │  RWKV.cpp · RWKV-v7-World-1.5B        │                     │
│  │  Minimal HTTP API             :8082    │ ← always-on watch   │
│  └────────────────────────────────────────┘                     │
└─────────────────────────────────────────────────────────────────┘
```

**Node roles:**
- **Node A** reasons, plans, reflects, integrates. It does not write code.
- **Node B** synthesizes code when asked. It does not plan or reflect.
- **Node C** watches everything. It does not generate content — it accumulates state and signals distress.
- **NPU** preprocesses every request before the 72B model sees it, and embeds every lesson in parallel with inference.

**SSH access for setup:** `ssh taylo@<node-ip>` — key-based auth established via `ssh-copy-id` during Node B/C setup scripts. Credentials are never stored in the repository.

---

## 3. Node B — The Reflex

### 3.1 Node B Setup

**On 192.168.1.69 (one-time, via SSH from Node A):**

```bash
# Install llama.cpp with CUDA
git clone https://github.com/ggerganov/llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)

# Serve Qwen2.5-Coder-14B-Instruct (Q4_K_M ≈ 9GB VRAM, fits in 16GB)
./build/bin/llama-server \
  --model ./models/qwen2.5-coder-14b-instruct-q4_k_m.gguf \
  --host 0.0.0.0 --port 8081 \
  --n-gpu-layers 999 \
  --ctx-size 8192 \
  --parallel 2
```

A `scripts/setup_node_b.sh` in the repo documents this reproducibly. The server exposes an OpenAI-compatible API — already matched by the `coder` profile in `config.json`.

### 3.2 Routing Integration

The orchestrator's plan output gains an optional field: `"specialist": "coder"`. When a step requires code generation, the 72B model annotates it. A new `node_b_generate` virtual tool is registered in the Capability Registry:

```python
CapabilityDescriptor(
    name="node_b_generate",
    description="Generate any code using Qwen2.5-Coder-14B on Node B",
    capability_tags=["code_generation", "python", "bash", "sql", "any_language"],
    specialist_node="node_b",
    endpoint="http://192.168.1.69:8081/v1",
    health_check=async_ping_node_b,
)
```

`execute_node` detects `tool == "node_b_generate"` and calls the coder API directly with a focused coding system prompt (not the general orchestrator prompt — see Section 8.1). The generated code is returned as a string, the orchestrator then runs it via the existing `run_code` tool or writes it to disk.

**Node B gets its own focused system prompt** (in `identity.py`): terse, precise, no preamble, no explanation unless asked, expert-level code only. This directly addresses the Qwen laziness problem — the coder model is told it is a synthesis engine, not a general assistant.

### 3.3 Health Check and Fallback

On every tool call to `node_b_generate`, a health check pings `:8081/health`. If Node B is unreachable:
1. Registry marks `node_b_generate` as `is_available=False`
2. Fallback: orchestrator generates code directly (slower, uses :8080)
3. `POST /notify` → ntfy.sh: `"⚠️ NODE-B OFFLINE — Code generation degraded. Running on Node A."`
4. Circuit breaker: retry Node B health check every 60s, auto-restore when it comes back

---

## 4. Node C — The Subconscious

### 4.1 RWKV Setup on Pi 500+

```bash
# On 192.168.1.27
git clone https://github.com/RWKV/rwkv.cpp
mkdir build && cd build && cmake .. && make -j4

# Download RWKV-v7-World-1.5B (RWKV World handles multilingual + general reasoning)
# Quantize to Q4_0 for Pi RAM efficiency (~900MB)
./rwkv-quantize rwkv-v7-world-1.5b-f16.bin rwkv-v7-world-1.5b-q4_0.bin Q4_0

# Thin Python HTTP wrapper serves the watchdog API
# jaraxxus/watchdog/pi_server.py — deployed to Pi
```

A `scripts/setup_node_c.sh` handles this via SSH. The Pi runs the watchdog server as a systemd service (`jaraxxus-watchdog.service`).

### 4.2 Event Ingestion

`jaraxxus/watchdog/log_streamer.py` — an async background task in the main Jaraxxus process. It intercepts every significant agent event and POSTs it to the Pi:

```python
# Events sent to Pi (POST http://192.168.1.27:8082/ingest)
{"event": "PLAN_CREATED",   "task_id": "...", "steps": 3, "ts": 1234567890}
{"event": "TOOL_CALL",      "tool": "node_b_generate", "ts": ...}
{"event": "TOOL_RESULT",    "success": false, "error": "Permission denied", "ts": ...}
{"event": "RETRY",          "failure_counter": 2, "ts": ...}
{"event": "PLAN_COMPLETE",  "steps_taken": 3, "ts": ...}
```

RWKV processes each event token-by-token, updating its hidden state. The hidden state IS the memory — it accumulates the full behavioral history of the session without growing in RAM or slowing down.

### 4.3 Distress Detection and Interrupt

The Pi evaluates its RWKV hidden state on a sliding window and detects:

| Pattern | Detection Logic | Alert Type |
|---|---|---|
| **LOOP** | Same error string in 3+ consecutive TOOL_RESULT events | `LOOP` |
| **THRASH** | PLAN_CREATED → RETRY → PLAN_CREATED cycle, no PLAN_COMPLETE | `THRASH` |
| **STALL** | Same task_id active > N minutes, no TOOL_RESULT | `STALL` |
| **CASCADE** | failure_counter climbing across multiple distinct task_ids | `CASCADE` |

When distress detected, Pi calls back to Node A:

```
POST http://nexus:8888/watchdog/alert
{
  "alert": "THRASH",
  "confidence": 0.87,
  "context": "File permission error on /tmp/jaraxxus recurring across 4 retries",
  "recommendation": "ESCALATE_TO_REASONER"
}
```

New `AgentState` field: `watchdog_alerts: list[dict]`. The `reflect_node` reads it — a `ESCALATE_TO_REASONER` recommendation skips remaining retry attempts and jumps directly to Lifeline Level 2.

### 4.4 Node C Fallback

If Pi is unreachable on startup or mid-session:
- Log warning, disable watchdog module
- Continue without watchdog alerts (system still fully functional)
- `ntfy.sh`: `"⚠️ NODE-C OFFLINE — Watchdog subconscious unavailable. Self-monitoring only."`
- Retry connection every 120s

---

## 5. NPU — The Sensory Layer

### 5.1 Toolchain Setup

AMD XDNA2 NPU on Ryzen AI MAX+ accessed via ONNXRuntime with AMD NPU Execution Provider:

```bash
pip install onnxruntime-genai
# AMD Ryzen AI Software provides the NPU EP
# Installs: npu-smi, xrt-smi, ryzen-ai-software
```

### 5.2 Job 1: Codex Embedder (NPU-accelerated)

Export `all-MiniLM-L6-v2` to ONNX INT8, run on NPU:

```python
# jaraxxus/memory/embedder.py
class NPUEmbedder:
    def __init__(self, onnx_path: str):
        providers = ["VitisAIExecutionProvider", "CPUExecutionProvider"]  # NPU with CPU fallback
        self._session = ort.InferenceSession(onnx_path, providers=providers)

    def embed(self, text: str) -> list[float]:
        # Non-blocking — NPU runs in parallel with CPU inference
        ...
```

`codex.py` replaces direct `sentence_transformers` calls with `NPUEmbedder`. The CPU fallback means Phase 2 behavior is preserved if the NPU EP is unavailable. Embeddings no longer block the main LLM inference pipeline.

### 5.3 Job 2: Intent Classifier

Same ONNX session, tiny linear head using prototype embeddings:

```python
INTENT_PROTOTYPES = {
    "CODE_GENERATION": "Write a Python script that implements...",
    "FILESYSTEM":      "Read the file at path and return...",
    "RESEARCH":        "Search for current information about...",
    "REASONING":       "Analyze why this error occurs and explain...",
    "DIRECT_ANSWER":   "What is the capital of France?",
    "AGENTIC":         "Set up, configure, and deploy the service...",
}
```

Incoming message → NPU embedding → cosine similarity → intent class + confidence.

Result injected into `plan_node` as system addendum:
```
NPU pre-classification: CODE_GENERATION (confidence: 0.91)
Routing hint: Consider delegating code synthesis to Node B.
```

The orchestrator still decides — this is a signal, not an override. When Phase 4 adds new capabilities (PDF reader, Roomba controller), new prototype embeddings are added and the NPU immediately routes to them. No retraining.

**NPU fallback:** if `VitisAIExecutionProvider` not available, fall back to `CPUExecutionProvider`. Intent classification skipped silently if NPU unavailable, embedder falls back to original CPU sentence-transformers.

---

## 6. Dynamic Capability Registry

`jaraxxus/tools/registry.py` — the architectural spine of the evolutionary system.

```python
@dataclass
class CapabilityDescriptor:
    name: str                      # "node_b_generate"
    description: str               # Human-readable capability description
    capability_tags: list[str]     # ["code_generation", "python", "bash"]
    specialist_node: str           # "node_b" | "orchestrator" | "reasoner" | "node_c"
    endpoint: str | None           # Remote URL if applicable
    health_check: Callable | None  # Async availability check
    is_available: bool = True      # Runtime state
    metadata: dict = field(default_factory=dict)
```

**Registry operations:**
- `register(descriptor)` — add capability (startup + runtime)
- `deregister(name)` — remove capability
- `get_available(tags=None)` — query available capabilities by tag
- `health_check_all()` — periodic availability sweep
- `hot_reload()` — re-discover MCP server tools without restart

**HTTP API:**
- `GET /tools/capabilities` — introspect all registered capabilities
- `POST /tools/register` — register new capability at runtime
- `DELETE /tools/{name}` — deregister

On startup, `mcp_bridge.py` populates the registry. Phase 4's self-written MCP servers call `POST /tools/register` and are immediately available — no restart, no code changes. This is the Roomba hook.

---

## 7. The Complete Lifeline Protocol

```
LEVEL 1 — SELF-CORRECTION                     [ALREADY BUILT]
  Trigger:  failure_counter < max_retries
  Action:   Orchestrator mutates approach, retries
  Note:     Watchdog THRASH/LOOP can short-circuit directly to Level 2

LEVEL 2 — DEEP THOUGHT                        [PHASE 3 NEW]
  Trigger:  max_retries exhausted OR watchdog recommends ESCALATE_TO_REASONER
  Model:    DeepSeek-R1-Distill-Qwen-32B (reasoner profile on :8080)
  Action:   Full chain-of-thought analysis of failure context
            Returns: root cause diagnosis + structurally different approach
            Resets failure_counter, orchestrator retries with reasoner's insight
  Notify:   ntfy "🔴 Reasoner engaged after N failures"

LEVEL 3 — ANTIGRAVITY (Gemini CLI)            [PHASE 3 NEW]
  Trigger:  Reasoner fails to resolve after its attempts
  Tool:     gemini CLI (Google Antigravity platform, Flash 2.0 free tier)
            Local-first integrity: this is a fallback, not a dependency
  Action:   Package {original_task, all_attempts, all_errors, reasoner_analysis}
            Prompt: "I am a local autonomous agent. Provide a heuristic fix."
            Inject response as system context, orchestrator retries
  Notify:   ntfy "🔴 Antigravity consulted — Level 3 lifeline active"

LEVEL 4 — THE NARRATOR (Claude Code CLI)      [NUCLEAR / GATED]
  Trigger:  Antigravity fails to resolve OR task flagged CRITICAL by user
  Tool:     claude CLI (Claude Code, installed on Node A)
  Gate:     EXPLICIT USER AUTHORIZATION REQUIRED

  Authorization flow:
    1. HALT all task execution
    2. Assemble authorization package:
         • Original task description
         • All N attempts with timestamps
         • All error messages and stack traces
         • Reasoner's chain-of-thought analysis
         • Antigravity's response
         • EXACT prompt to be sent to Claude Code CLI
    3. ntfy notification:
         "🚨 NARRATOR AUTHORIZATION REQUESTED
          Task: [summary]
          Attempts: N | Last error: [error]
          Authorize: https://nexus:8888/lifeline/authorize?t=<uuid>"
    4. Blackwall UI: "NARRATOR PENDING" modal with full context + [AUTHORIZE] [DENY]
    5. Token expires in 10 minutes → automatic DENY if no response
    6. If AUTHORIZED:
         → claude -p "<crafted prompt>"
         → Output injected as high-priority system context
         → Orchestrator retries with full Claude Code guidance
    7. If DENIED or expired:
         → Structured failure surfaced to user in UI
         → Full failure log written to ~/.jaraxxus/logs/failures.jsonl
         → ntfy: "Task failed. Human review required."
```

---

## 8. Identity Layer Extensions

### 8.1 Role-Specific System Prompts

`jaraxxus/identity.py` is extended with role-specific prompts. The current single `build_system_prompt()` becomes:

```python
def build_orchestrator_prompt(identity_name: str) -> str: ...  # Existing, refined
def build_coder_prompt() -> str: ...                           # Node B — terse, expert
def build_reasoner_prompt() -> str: ...                        # Deep thought mode
def build_watchdog_prompt() -> str: ...                        # Pi RWKV context window
```

The coder prompt tells Node B it is a **synthesis engine**: no preamble, no explanation, no apology, just correct and efficient code. This directly addresses default Qwen behavior in code generation mode.

The reasoner prompt enables chain-of-thought mode in DeepSeek-R1: it is given explicit permission to reason at length before concluding, and is told it is the last line of local defense before external consultation.

### 8.2 Phase 5 Hook

The full persona development (motivational architecture, identity reinforcement, embodied intelligence framing) is Phase 5. Phase 3 establishes the technical substrate — role-specific prompts, multi-node identity consistency — that Phase 5 builds the full persona on top of.

---

## 9. Notification System

`jaraxxus/notify.py` — thin wrapper around ntfy.sh.

```json
// config.json additions
"notifications": {
    "enabled": true,
    "ntfy_url": "https://ntfy.sh",
    "ntfy_topic": "jaraxxus-taylo",
    "min_severity": "warning"
}
```

```python
async def notify(title: str, body: str, severity: str, url: str | None = None):
    # POST to ntfy.sh/{topic}
    # Headers: Title, Priority, Tags, Click (for auth URLs)
```

| Severity | ntfy priority | Use |
|---|---|---|
| `info` | 2 | Task complete, node restored |
| `warning` | 3 | Node offline, degraded mode |
| `alert` | 4 | Watchdog trigger, lifeline L2/L3 active |
| `critical` | 5 | Lifeline L4 auth request, full failure |

---

## 10. Resilience Matrix

| Scenario | System behavior | User notification |
|---|---|---|
| Node B offline | Orchestrator generates code directly (slower) | ⚠️ warning |
| Node C offline | No watchdog alerts, self-monitoring only | ⚠️ warning |
| NPU unavailable | CPU embeddings + no intent classifier | Silent fallback |
| All nodes offline | Node A operates standalone, no code specialist | ⚠️ warning |
| Node B restored | Registry auto-restores, circuit breaker resets | ✅ info |
| Node C restored | Watchdog reconnects, resumes state accumulation | ✅ info |
| Full task failure (all lifelines) | Structured failure, log written | 🚨 critical |

**The Evo X2 (Node A) is the only single point of failure.** All other nodes enhance capability; none are required for basic operation.

---

## 11. Blackwall UI Additions

- **Node routing indicator** in header: `[NEXUS]` / `[NODE-B]` / `[REASONER]` lights active
- **Watchdog status**: Pi heartbeat pulse in ICE Monitor; alert events appear in crimson
- **Degradation banner**: ice-blue warning bar when any node is offline ("NODE-B OFFLINE — REFLEX DEGRADED")
- **Lifeline indicator**: current lifeline level displayed during escalation
- **NARRATOR PENDING modal**: full authorization context, [AUTHORIZE] / [DENY] buttons, countdown timer
- **Capability panel**: `GET /tools/capabilities` rendered as live list in new tab

---

## 12. New File Structure

```
jaraxxus/
├── tools/
│   ├── registry.py              # CapabilityDescriptor + CapabilityRegistry
│   ├── node_b.py                # Node B async client + node_b_generate tool
│   └── mcp_bridge.py            # Modified: auto-registers into registry
├── watchdog/
│   ├── __init__.py
│   ├── log_streamer.py          # Async event forwarder to Pi
│   ├── watchdog_client.py       # HTTP client for Pi API
│   └── pi_server.py             # Deployed to Pi: RWKV wrapper + HTTP API
├── memory/
│   ├── embedder.py              # NPU-accelerated embedder (ONNX + CPU fallback)
│   ├── codex.py                 # Modified: uses embedder.py
│   ├── history_store.py         # Unchanged
│   └── working.py               # Unchanged
├── lifeline/
│   ├── __init__.py
│   ├── reasoner.py              # Level 2: DeepSeek-R1 escalation
│   ├── antigravity.py           # Level 3: Gemini CLI wrapper
│   └── narrator.py              # Level 4: Claude Code CLI + auth flow
├── identity.py                  # Extended: role-specific prompts
├── notify.py                    # ntfy.sh notification wrapper
└── api/
    └── server.py                # Extended: /watchdog/alert, /lifeline/authorize,
                                 #           /tools/capabilities, /tools/register

scripts/
├── setup_node_b.sh              # SSH setup for AM5 tower
├── setup_node_c.sh              # SSH setup for Pi 500+
└── setup_npu.sh                 # NPU toolchain setup on Evo X2

tests/
├── test_registry.py
├── test_node_b.py
├── test_watchdog.py
├── test_embedder.py
├── test_lifeline.py
├── test_notify.py
└── test_phase3_smoke.py
```

---

## 13. Success Criteria for Phase 3

1. Node B (192.168.1.69) serves Qwen2.5-Coder-14B; "write a Python script to list files" routes there and returns working code
2. Node C (192.168.1.27) RWKV watchdog detects a simulated loop (same error injected 4 times) and sends an interrupt to Node A within 30 seconds
3. NPU embedder runs `all-MiniLM-L6-v2` ONNX on NPU; intent classifier correctly classifies 5/6 manual test cases
4. Capability Registry hot-loads a new dummy tool via `POST /tools/register` without restart
5. Lifeline Level 2 (Reasoner) triggers after 3 failures on a deliberately broken task
6. Lifeline Level 3 (Gemini CLI) triggers after Reasoner failure; `gemini` binary executes and returns output
7. Lifeline Level 4 (Narrator) sends ntfy notification with full context + authorization URL; DENY works; AUTHORIZE invokes `claude` CLI
8. Killing Node B's llama-server → system degrades gracefully, ntfy notification arrives, orchestrator continues on Node A
9. All tests pass: `pytest tests/ -q` → 150+ (106 Phase 1+2 + Phase 3 additions)
10. `sudo systemctl restart jaraxxus` → all four components initialize in boot log

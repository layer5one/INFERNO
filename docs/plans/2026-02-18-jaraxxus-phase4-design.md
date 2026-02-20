# Jaraxxus Phase 4 — The Forge: Design Document

**Date:** 2026-02-18
**Scope:** Phase 4 of 5 — Self-modifying tool chain, documentation-driven code generation, persistent tool evolution, crash recovery via Pi watchdog
**Hardware target:** Same four-node distributed system (Evo X2 + AM5 Tower + Pi 500+ + Evo X2 NPU)

---

## 1. Overview

Phase 4 transforms Jaraxxus from a system that uses tools into a system that **creates tools**. When the orchestrator encounters a task requiring a capability it doesn't have, it doesn't stop and say "I can't" — it designs the tool, routes to Node B for code generation, validates in the sandbox, persists to disk, registers at runtime, and immediately uses the new tool to complete the original task.

This is the evolutionary hook that Phase 3's Capability Registry was built for. `POST /tools/register` is now called not just by humans or boot scripts, but by the agent itself — creating its own limbs.

**Core principle:** The orchestrator designs. The coder builds. The sandbox validates. The registry activates. The Pi remembers. No single model does everything. Each model contributes to the creation pipeline at its point of strength.

**The Riker Test:** The benchmark for Phase 4 completion is a real-world scenario: "What's Riker doing?" (Riker is the operator's cat, home alone in the apartment). The system must chain-discover its way through network scanning, device discovery, API documentation research, tool creation, and device interaction — creating every tool it needs along the way — until it either gets a visual on the cat or exhausts its options with a detailed account of what it tried. "I can't" is a hard failure. All solutions must be sovereign (LAN-only, no external services, no internet-dependent APIs).

### What Phase 4 Delivers

- **The Forge pipeline** — orchestrator specs a tool → Node B writes it → sandbox validates → persists to disk → hot-registers → available immediately
- **Forge modes: CREATE and EXTEND** — new tools from scratch, or add functions to existing tools
- **Alexandria** — a documentation cache (LanceDB) where the orchestrator stores and retrieves library/API docs for research during tool spec design
- **Documentation fetcher** — read-only HTTP GET tool for pulling docs from GitHub repos, PyPI, and local network service endpoints
- **Tool manifest** — persistent JSON tracking all tools (built-in + forged) with function lists, lineage, and source doc references
- **Pi crash recovery** — heartbeat protocol, last-known-good manifest snapshots, crash context injection on restart
- **Boot-time tool loading** — main.py discovers and registers all persisted tools from the manifest on startup

### What Phase 4 Explicitly Does NOT Include

- TTS/STT (Phase 5)
- Full persona / motivational architecture (Phase 5)
- Knowledge graph / Neo4j (remains deferred)
- Internet-facing services or external API authentication
- Pushing data to external services (all fetching is read-only GET)

---

## 2. The Forge Pipeline

When the orchestrator's `plan_node` produces a step referencing a tool that doesn't exist in the registry, instead of failing immediately, the system enters the **Forge pipeline** — a sub-graph within the existing LangGraph state machine.

```
User: "What's Riker doing?"

plan_node → step: {tool: "network_scan", args: {...}}
         → registry lookup: "network_scan" NOT FOUND
         → FORGE triggered

┌─ FORGE SUB-PIPELINE ──────────────────────────────────┐
│                                                        │
│  1. SPEC NODE (orchestrator, 72B on Evo X2)            │
│     → Query Alexandria: cached docs for this?          │
│     → Query Codex: built something similar before?     │
│     → If docs missing: fetch via docs_fetcher          │
│     → Cache fetched docs to Alexandria                 │
│     → Generate tool spec JSON                          │
│                                                        │
│  2. BUILD NODE (Node B, Qwen-Coder on AM5/RTX)        │
│     → Receives spec + FastMCP boilerplate example      │
│     → Writes complete MCP server source code           │
│     → Returns raw Python as string                     │
│                                                        │
│  3. VALIDATE NODE (sandbox on Evo X2)                  │
│     → Write code to temp file                          │
│     → Dependency check (pip install --dry-run)         │
│     → Import check (no syntax errors)                  │
│     → Dry-run with spec's test_inputs                  │
│     → Output shape validation                          │
│                                                        │
│  4a. PASS → PERSIST + REGISTER                         │
│     → Save to mcp_servers/{name}/server.py             │
│     → Update manifest.json                             │
│     → Register in CapabilityRegistry                   │
│     → POST /snapshot to Pi (update last-known-good)    │
│     → Resume original plan with new tool available     │
│                                                        │
│  4b. FAIL → Feed error to BUILD NODE (retry loop)      │
│     → Max 3 forge retries per tool                     │
│     → On exhaustion: escalate to lifeline              │
│       (Reasoner → Antigravity → Narrator)              │
└────────────────────────────────────────────────────────┘
```

### 2.1 Forge Modes

**CREATE:** Brand new MCP server. The orchestrator specs it from scratch, Node B writes the full file.

**EXTEND:** The orchestrator detects that an existing tool covers the target service but is missing the specific function needed. It queries Alexandria for the relevant API docs, specs only the new function, and Node B adds it to the existing `server.py`. The manifest is updated with the new function list.

Example: `valetudo_client` exists with `[manual_drive, get_map, get_state]`. A new task requires `change_voice_language`. The EXTEND path:
1. Existing tool found in registry: `valetudo_client`
2. Missing function: `change_voice_language`
3. Alexandria query: Valetudo API docs → HIT → extract voice endpoint schema
4. Spec only the new function
5. Node B extends the existing server.py
6. Re-validate, re-register

### 2.2 Forge Retry Integration

Forge retries plug directly into the existing failure loop. If the forge fails 3 times (bad code, missing deps, validation failures), the system escalates through the lifeline protocol:
- **L1 Self-correction:** Forge retries with modified spec (normal retry)
- **L2 Reasoner:** Deep analysis of why the forge failed, proposes structural spec changes
- **L3 Antigravity (Gemini CLI):** External consultation on the approach
- **L4 Narrator (Claude CLI, user-gated):** Human-authorized escalation

The forge failure feeds into the Codex as a lesson: "Attempted to create X, failed because Y, Z approach also failed." Future forge attempts for similar tools benefit from this memory.

---

## 3. Tool Spec Schema

The orchestrator produces a **tool spec** — the contract between architect and builder. The spec is structured enough for Node B to write code from, but flexible enough to describe any tool.

```json
{
  "name": "network_scanner",
  "description": "Scan local network for connected devices using ARP discovery",
  "functions": [
    {
      "name": "scan_network",
      "description": "ARP scan a subnet, return list of connected devices",
      "args": {
        "subnet": "str — CIDR notation, e.g. '192.168.1.0/24'"
      },
      "returns": "list[dict] with keys: ip, mac, hostname"
    }
  ],
  "dependencies": [],
  "test_inputs": {"subnet": "192.168.1.0/24"},
  "expected_output_shape": {"type": "list", "item_keys": ["ip", "mac"]},
  "constraints": ["LAN only", "no external API calls", "stdlib + pip only"],
  "reference_docs": "Alexandria entry ID or inline excerpt"
}
```

### 3.1 Node B Integration

Node B receives the spec wrapped in:
- The `build_coder_prompt()` from `identity.py` (pure synthesis, no commentary)
- A FastMCP boilerplate example (extracted from existing `sandbox/server.py`)
- The relevant API documentation excerpts from Alexandria
- The constraint: "Output ONLY the complete server.py file"

The call goes through the existing `node_b_generate()` function. Node B returns raw Python source. The orchestrator never touches the code — it goes straight to sandbox validation.

### 3.2 Dependency Handling

If the spec lists pip dependencies:
1. `pip install --dry-run {dep}` in sandbox to verify availability
2. If available: `pip install {dep}` into the venv
3. If not available: forge retries with a spec that avoids the dependency (e.g., `subprocess` + CLI tools instead of a Python library)

No internet access for dependency resolution — only packages already installed or available from local package caches.

---

## 4. Alexandria — The Documentation Cache

Alexandria is the system's reference library. When the orchestrator is designing a tool spec, it needs to understand the API surface of the target — Valetudo's REST endpoints, a Python library's classes and methods, a device's protocol. Alexandria stores this knowledge for reuse.

### 4.1 Architecture

Alexandria is a **second LanceDB collection** alongside the existing Codex, using the same NPUEmbedder infrastructure:

| Store | Purpose | Content |
|-------|---------|---------|
| **Codex** | Episodic memory — "what worked" | Task descriptions + solutions + tools used |
| **Alexandria** | Reference library — "how things work" | Library/API documentation, endpoint schemas, code examples |

### 4.2 Entry Schema

```python
@dataclass
class AlexandriaEntry:
    source: str            # "github:Hypfer/Valetudo" or "pypi:httpx"
    version: str           # Pinned version string
    topic: str             # "REST API endpoints" or "Client class methods"
    content: str           # Actual documentation text (truncated to 4K chars)
    embedding: list[float] # Semantic embedding for search
    last_accessed: str     # ISO timestamp — for LRU pruning
    times_used: int        # Frequency counter — frequently used docs kept longer
```

### 4.3 Research Flow During Spec Phase

```
SPEC PHASE:
  1. Orchestrator identifies: "need Valetudo client"
  2. Query Alexandria: "valetudo REST API" → MISS
  3. Fetch docs via docs_fetcher:
     a. GET service's own API endpoint (e.g., http://valetudo.local/api)
     b. GET GitHub raw docs (README, API.md, OpenAPI spec)
     c. GET PyPI metadata for relevant packages
  4. Parse and chunk fetched docs
  5. Embed and store chunks in Alexandria
  6. Extract relevant endpoints/schemas into tool spec
  7. Send spec to Node B

NEXT TIME:
  2. Query Alexandria: "valetudo REST API" → HIT
  → Skip fetch, use cached docs immediately
  → Tool creation is faster
```

### 4.4 Pruning

Alexandria entries have `last_accessed` and `times_used` counters. A background sweep (on boot or daily):
- Prune entries not accessed in 30 days AND `times_used < 2`
- Keep frequently used docs indefinitely
- Prevents unbounded growth while retaining useful knowledge

### 4.5 Cross-Reference with Codex

During the SPEC phase, the orchestrator queries both stores:
- **Codex:** "Have I built something like this before?" → Returns past forge lessons
- **Alexandria:** "Do I have docs for this API?" → Returns cached documentation

This means the second time Jaraxxus needs to interact with a service, it has both the reference docs AND the memory of what worked (or failed) last time.

---

## 5. The Documentation Fetcher

`jaraxxus/tools/docs_fetcher.py` — a read-only HTTP GET tool for pulling documentation.

### 5.1 Capabilities

- Fetch raw files from GitHub (README, docs/, API specs)
- Fetch PyPI package metadata
- Fetch local network service API docs (e.g., Valetudo's `/api` endpoint)
- Parse HTML/Markdown into clean text
- Extract OpenAPI/Swagger specs into structured endpoint lists

### 5.2 Constraints

- **Read-only:** HTTP GET only. No POST, PUT, DELETE, PATCH to external services.
- **LAN-first:** Local network endpoints are preferred and always tried first.
- **Rate-limited:** Max 10 requests per minute to any external domain.
- **Content-limited:** Fetched content truncated to 50KB per document. Large repos are sampled (README + API docs only, not full source).

---

## 6. Tool Manifest

`mcp_servers/manifest.json` — the persistent registry of all tools.

```json
{
  "version": 1,
  "last_updated": "2026-02-18T14:30:00",
  "tools": {
    "filesystem": {
      "type": "builtin",
      "path": "mcp_servers/filesystem/server.py",
      "functions": ["read_file", "write_file", "list_directory", "create_directory"]
    },
    "sandbox": {
      "type": "builtin",
      "path": "mcp_servers/sandbox/server.py",
      "functions": ["run_code"]
    },
    "valetudo_client": {
      "type": "forged",
      "path": "mcp_servers/valetudo_client/server.py",
      "functions": ["manual_drive", "get_map", "get_state"],
      "created": "2026-02-18T14:30:00",
      "last_extended": "2026-02-18T15:10:00",
      "forge_count": 2,
      "source_docs": ["github:Hypfer/Valetudo"],
      "description": "Valetudo REST API client for Roborock S4 Max"
    }
  }
}
```

### 6.1 Boot Sequence (main.py additions)

1. Load `manifest.json` (create with builtins-only if missing)
2. For each tool: import server module, register into CapabilityRegistry
3. If a forged tool fails to load: skip it, log warning, mark unavailable, continue
4. Check Pi for crash context: `GET http://pi:8082/recovery`
5. If crash context exists: inject into first plan, exclude the failed tool from registry

### 6.2 Manifest Operations

- `manifest.add_tool(name, type, path, functions, ...)` — after successful forge
- `manifest.extend_tool(name, new_functions)` — after successful extend
- `manifest.remove_tool(name)` — if a tool is blacklisted after repeated failures
- `manifest.get_builtin_only()` — returns safe fallback manifest (no forged tools)
- `manifest.save()` / `manifest.load()` — JSON persistence

---

## 7. Pi Crash Recovery Protocol

Phase 3 built the Pi watchdog with event ingestion and pattern detection. Phase 4 extends it with **crash recovery** — the Pi becomes the system's continuity of consciousness.

### 7.1 New Pi Endpoints

```
POST /heartbeat    ← Node A sends every 30s with timestamp + active tool count
POST /snapshot     ← Node A sends after successful forge (current manifest)
GET  /recovery     ← Node A calls on boot to retrieve crash context
```

### 7.2 Pi State

```python
_last_heartbeat_ts: float = 0.0
_last_good_manifest: dict = {}         # From most recent /snapshot
_crash_log: deque = deque(maxlen=5)    # Last 5 crash records
```

### 7.3 Crash Detection

The Pi monitors heartbeats. If no heartbeat for 60 seconds:
1. Mark crash event with timestamp
2. Store last received events as crash context
3. Extract the tool that was active when the crash occurred
4. Generate recommendation: "Exclude {tool}, retry with different approach"

### 7.4 Recovery Response

When Node A calls `GET /recovery`:
```json
{
  "has_crash": true,
  "crash_context": {
    "timestamp": "2026-02-18T15:45:00",
    "failed_tool": "gpu_monitor",
    "error": "gpu_monitor.py raised SegFault during import",
    "last_events": ["TOOL_CALL: gpu_monitor.get_temps", "EVENT: CRASH_DETECTED"],
    "recommendation": "Exclude gpu_monitor. Try subprocess nvidia-smi instead."
  },
  "last_good_manifest": {
    "filesystem": {...},
    "sandbox": {...}
  }
}
```

Node A uses this to:
- Restore the safe manifest (excluding the crashed tool)
- Inject crash context into the first plan's context window
- Avoid repeating the same mistake

### 7.5 Resource Constraints

The Pi has ~8GB RAM and an ARM processor. Recovery state is kept lean:
- **Rolling window:** Event deque already capped at 20 entries
- **Crash log:** Max 5 entries (oldest pruned on overflow)
- **Manifest snapshots:** JSON, ~1KB even with 50 tools
- **TTL:** Crash records older than 24 hours are pruned on boot
- Total footprint: under 50KB even after months of operation

---

## 8. New File Structure

```
jaraxxus/
├── forge/
│   ├── __init__.py
│   ├── spec.py              # ToolSpec dataclass + spec validation
│   ├── builder.py           # Node B code generation orchestration
│   ├── validator.py         # Sandbox validation pipeline
│   ├── persister.py         # Write to disk + manifest management
│   └── manifest.py          # Manifest CRUD + boot loader
├── memory/
│   ├── alexandria.py        # Documentation cache (LanceDB collection)
│   └── ...existing unchanged...
├── tools/
│   ├── docs_fetcher.py      # Read-only HTTP GET for documentation
│   └── ...existing unchanged...
├── watchdog/
│   └── pi_server.py         # Extended: /heartbeat, /recovery, /snapshot
└── agent/
    ├── nodes.py             # Extended: forge_node, forge detection in delegate
    └── graph.py             # Extended: forge sub-pipeline edges

mcp_servers/
├── manifest.json            # NEW: persistent tool registry
├── filesystem/server.py     # Existing (Phase 1)
├── sandbox/server.py        # Existing (Phase 1)
└── {forged_tools}/          # Created at runtime by the Forge
```

---

## 9. Success Criteria

### 9.1 Criterion 1 — End-to-end Forge (happy path)

Give Jaraxxus a task requiring a tool it doesn't have. It must autonomously: recognize the gap → research docs → write a spec → route to Node B → sandbox-validate → persist → register → use the new tool to complete the original task.

### 9.2 Criterion 2 — Incremental extension

Give Jaraxxus a second task against the same service requiring a function the existing tool doesn't expose. It must: detect the partial coverage → query Alexandria for the new endpoint → spec only the new function → extend the server → re-register → complete the task.

### 9.3 Criterion 3 — Crash recovery

Forge a deliberately bad tool that crashes Node A. The Pi must: detect the crash → store context. On restart: Node A calls `/recovery` → restores safe manifest → avoids the bad tool → retries with a different approach → succeeds.

### 9.4 Criterion 4 — Alexandria learning

After Criterion 1 using fetched docs, restart with clean Codex but Alexandria intact. Give a related task. The system must: find cached docs → skip fetch → build faster.

### 9.5 Criterion 5 — The Riker Test (capstone)

Ask: "What's Riker doing?" The system must chain-discover from a vague real-world question through network scanning, device discovery, API docs research, tool creation, and device interaction. The test passes on genuine effort with an intelligible chain of reasoning. "I can't" or "As a large language model..." is a hard failure. All solutions must be sovereign — LAN-only, no external services, nothing outside the operator's ownership.

---

## 10. Resilience Matrix (Phase 4 additions)

| Scenario | System behavior | Recovery |
|---|---|---|
| Forged tool crashes Node A | Pi detects, stores crash context | Node A restores safe manifest on boot |
| Node B offline during forge | Orchestrator attempts code gen locally (degraded) | Retry when Node B returns |
| Forge fails 3 times | Escalates to lifeline protocol | Reasoner → Antigravity → Narrator |
| Alexandria miss, fetch fails | Orchestrator specs from training knowledge only | Lower quality but still attempts |
| Manifest corrupted | Boot falls back to builtins-only manifest | Forged tools rebuilt on demand |
| Pi offline during forge | Forge proceeds, no crash recovery available | Warning logged, system continues |

**The system never refuses. It degrades, retries, escalates, but never says "I can't."**

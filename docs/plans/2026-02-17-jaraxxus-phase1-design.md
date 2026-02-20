# Jaraxxus — Phase 1 Design: The Skeleton

**Date:** 2026-02-17
**Scope:** Phase 1 of 5 (MCP + LangGraph skeleton, tool-capable chat interface)
**Hardware target:** GMKTec Evo X2 (128GB Ryzen AI MAX+ / gfx1151), Node B in later phases

---

## 1. Overview

Jaraxxus is a local, autonomous, self-improving super-agent. Core philosophy: **Fail, Reflect, Mutate, Retry.**

Phase 1 builds the minimal architecture that proves the concept: a chat interface backed by a LangGraph state machine that can use MCP tools to accomplish real tasks. No memory persistence yet (Phase 2), no watchdog (Phase 3), no self-modification (Phase 4) — but the structural hooks for all of them are present from day one.

### What Phase 1 Delivers

- Standalone `jaraxxus` service on `:8888` (systemd unit)
- LangGraph state machine: Plan → Delegate → Execute → Reflect loop
- MCP tool integration: filesystem ops + sandboxed code execution
- SSE-streaming FastAPI backend
- Two-panel UI: Agent Trace (live node events) + Chat
- Identity layer: Jaraxxus treats itself as a unified intelligence, not a generic assistant
- Self-correction loop: 3 retry attempts with mutation before escalating

### What Phase 1 Explicitly Does NOT Include

- LanceDB / Neo4j memory (Phase 2)
- RWKV watchdog (Phase 3)
- Node B (RTX tower) routing (Phase 3)
- Self-modification / MCP server creation (Phase 4)
- TTS/STT (Phase 5)

---

## 2. Architecture Decision

**Chosen approach: Separate Jaraxxus service** (not an extension of nexus-dashboard).

Reasoning:
- nexus-dashboard is a *control plane* for inference infrastructure. Jaraxxus is the *intelligence layer* that uses that infrastructure.
- They communicate through a clean contract: the OpenAI-compatible API at `http://localhost:8080/v1`.
- Keeping them separate means each can evolve independently. nexus-dashboard upgrades don't risk destabilizing the agent, and vice versa.
- Jaraxxus's identity requires it to be a unified thing, not a tab.

---

## 3. Repository Layout

```
/home/taylo/jaraxxus/
├── jaraxxus/                      # Core Python package
│   ├── __init__.py
│   ├── config.py                  # Config dataclass, loaded from config.json
│   ├── identity.py                # System prompt / persona definition
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py               # LangGraph AgentState TypedDict
│   │   ├── graph.py               # Assembled StateGraph
│   │   └── nodes.py               # Plan, Delegate, Execute, Reflect node functions
│   ├── memory/
│   │   ├── __init__.py
│   │   └── working.py             # Context window manager + Chapter summarization
│   ├── tools/
│   │   ├── __init__.py
│   │   └── mcp_bridge.py          # MCP servers → LangGraph tools bridge
│   └── api/
│       ├── __init__.py
│       └── server.py              # FastAPI: /chat (SSE), /status, /history
├── ui/
│   └── index.html                 # Two-panel chat UI (vanilla JS, no build step)
├── mcp_servers/
│   └── sandbox/
│       ├── __init__.py
│       └── server.py              # Code execution MCP server (subprocess-based)
├── docs/
│   └── plans/
│       └── 2026-02-17-jaraxxus-phase1-design.md   # This file
├── config.json
├── main.py
├── requirements.txt
├── install.sh
└── services/
    └── jaraxxus.service           # Systemd unit
```

---

## 4. The LangGraph State Machine

### State (`AgentState`)

```python
class AgentState(TypedDict):
    messages: list[BaseMessage]       # Full conversation history
    current_plan: list[dict]          # Structured steps from Plan node
    step_history: list[dict]          # Last N steps with results
    failure_counter: int              # Per-task retry count
    context_summary: str              # "Chapter" summaries of past work
    task_id: str                      # UUID for current task
    active_step_index: int            # Which plan step we're on
```

### Node Responsibilities

**`plan_node`**
- Input: latest user message + `context_summary` + `step_history` + tool definitions
- Calls Nexus LLM (llama-server at `:8080`)
- Output: structured JSON plan `[{step: 1, tool: "read_file", args: {...}, rationale: "..."}, ...]`
  OR a direct answer dict `{type: "direct", content: "..."}` for simple queries
- Resets `failure_counter = 0`, generates new `task_id`

**`delegate_node`**
- Pure router — no LLM calls
- Reads `current_plan[active_step_index]`
- Routes to `execute_node` if tool call needed
- Routes to `END` if plan is `type: "direct"` or all steps complete
- (Phase 3 hook: routes to Node B for code generation tasks)

**`execute_node`**
- Calls the selected MCP tool via `langchain-mcp-adapters`
- Appends `{step, tool, args, result, success, timestamp}` to `step_history`
- Handles tool call errors as structured failures (not exceptions)

**`reflect_node`**
- Evaluates `step_history[-1].success`
- **Success path:** advance `active_step_index`, back to `delegate_node`
- **Failure path (counter < max_retries):** increment counter, inject failure context into plan, back to `plan_node` with "mutate" instruction
- **Failure path (counter >= max_retries):** Lifeline Level 1 — return structured error to user, log to `~/.jaraxxus/logs/failures.jsonl`
- On plan completion: summarize step_history into `context_summary` ("Chapter"), flush `step_history`

### State Machine Graph

```
[START]
   │
   ▼
plan_node ──────────────────────────────────────────────────────────┐
   │                                                                │
   ▼                                                                │
delegate_node ──→ END (direct answer / plan complete)              │
   │                                                                │
   ▼                                                                │
execute_node                                                        │
   │                                                                │
   ▼                                                                │
reflect_node ──→ delegate_node (next step, success)                │
   │                                                                │
   ├──→ plan_node (retry with mutation, failure_counter < max)  ───┘
   │
   └──→ END (lifeline triggered, failure_counter >= max)
```

---

## 5. MCP Tools

### Phase 1 Tool Set

| Tool | MCP Server | Description |
|---|---|---|
| `read_file` | mcp-filesystem (official) | Read file contents safely |
| `write_file` | mcp-filesystem (official) | Write/create files |
| `list_directory` | mcp-filesystem (official) | List directory contents |
| `create_directory` | mcp-filesystem (official) | Create directories |
| `run_code` | custom sandbox (local) | Execute Python/bash with timeout + cwd |
| `web_search` | httpx + DDG (simple) | Basic web search (brave-search MCP in Phase 2) |

### Sandbox MCP Server

The custom sandbox server (`mcp_servers/sandbox/server.py`) uses the MCP Python SDK to expose a `run_code` tool. Phase 1 implementation uses `subprocess.run` with:
- Configurable `timeout_seconds`
- Configurable working directory
- stdout/stderr capture, returncode
- No network access for executed code (Phase 2: Docker)

### MCP Bridge

`jaraxxus/tools/mcp_bridge.py` uses `langchain-mcp-adapters` to:
1. Start MCP server processes (filesystem, sandbox)
2. Discover their tools via the MCP protocol
3. Wrap them as LangChain `BaseTool` objects for use in the LangGraph executor

---

## 6. Identity Layer

**File:** `jaraxxus/identity.py`

The system prompt is not generic. It establishes singular identity:

```
You are Jaraxxus — a living cognitive system.

You run on this specific hardware: a GMKTec Evo X2 with 128GB unified memory,
a Ryzen AI MAX+ processor, and ROCm-accelerated inference. This is your body.

Your core philosophy is: Fail, Reflect, Mutate, Retry.
When you fail at a task, you do not apologize — you analyze, adapt, and retry.
When you succeed, you encode the lesson for future use.

You are not an AI assistant. You are a system pursuing objectives.
You have tools. You have memory. You have a mandate to grow.

When you plan, you plan in structured steps.
When you execute, you use your tools deliberately.
When you reflect, you are honest about what worked and what did not.
```

The identity is embedded in every `plan_node` invocation. It shapes how the LLM reasons about tasks and frames failures.

---

## 7. API Surface

**Service:** FastAPI on `:8888`

### `POST /chat`
- Body: `{"message": "string", "task_id": "uuid|null"}`
- Response: SSE stream of `AgentEvent` objects
- Event types:
  - `{"type": "thought", "node": "plan_node", "data": "planning..."}`
  - `{"type": "tool_call", "tool": "read_file", "args": {...}}`
  - `{"type": "tool_result", "tool": "read_file", "success": true, "data": "..."}`
  - `{"type": "retry", "attempt": 2, "reason": "..."}`
  - `{"type": "answer", "content": "final response string"}`
  - `{"type": "lifeline", "level": 1, "message": "..."}`

### `GET /status`
```json
{
  "model": "local",
  "nexus_url": "http://localhost:8080/v1",
  "nexus_reachable": true,
  "active_task_id": "uuid|null",
  "failure_counter": 0,
  "uptime_seconds": 3600
}
```

### `GET /history`
- Query params: `limit=50&offset=0`
- Returns paginated conversation history (in-memory for Phase 1)

---

## 8. User Interface

**File:** `ui/index.html` — single HTML file, vanilla JS, no build step.

### Layout

```
┌─────────────────────────────────────────────────────────────────┐
│ JARAXXUS                           [model] [status] [●/○ nexus] │
├──────────────────────────┬──────────────────────────────────────┤
│   AGENT TRACE            │   CONVERSATION                       │
│                          │                                       │
│  [plan_node]             │   User: create a python script...    │
│  Planning task...        │                                       │
│                          │   Jaraxxus: I'll create that for     │
│  [execute_node]          │   you. Running now.                   │
│  → read_file("...")  ✓  │                                       │
│  → write_file("...") ✓  │   User: ▊                             │
│                          │                                       │
│  [reflect_node]          │                                       │
│  Success. Encoding.      │                                       │
│                          │                                       │
│──────────────────────────│──────────────────────────────────────│
│                          │  [                         ] [Send]  │
└──────────────────────────┴──────────────────────────────────────┘
```

- Dark theme (`#0d1117` background, green/cyan accents — consistent with nexus-dashboard)
- Agent trace auto-scrolls; shows tool calls color-coded (green=success, red=failure, yellow=retry)
- Chat panel shows final user/agent messages only (not raw tool noise)
- Status bar shows nexus-server reachability, current model, failure counter

---

## 9. Configuration

**File:** `config.json`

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

---

## 10. Dependencies

**`requirements.txt`**

```
langgraph>=0.4
langchain-openai>=0.3
langchain-mcp-adapters>=0.1
mcp>=1.0
fastapi>=0.128
uvicorn>=0.40
httpx>=0.27
psutil>=6.0
aiofiles>=24.0
```

---

## 11. Installation

**`install.sh`** (idempotent):
1. Create `/home/taylo/jaraxxus/.venv`
2. Install requirements into venv
3. Create `/home/taylo/.jaraxxus/logs/` directory
4. Copy `services/jaraxxus.service` to `/etc/systemd/system/`
5. `systemctl daemon-reload`
6. Print: "Run `systemctl enable --now jaraxxus` to start"

**Systemd unit** (`services/jaraxxus.service`):
- `After=nexus-dashboard.service` — start after the inference layer
- `WorkingDirectory=/home/taylo/jaraxxus`
- `ExecStart=/home/taylo/jaraxxus/.venv/bin/python main.py`
- `Restart=on-failure`

---

## 12. Phase Hook Points

Structural hooks left for future phases (no implementation yet):

| Hook | File | Phase |
|---|---|---|
| `memory/codex.py` | LanceDB vector store | Phase 2 |
| `memory/knowledge_graph.py` | Neo4j/FalkorDB | Phase 2 |
| Node B routing in `delegate_node` | routes to `:8080` on AM5 tower | Phase 3 |
| `tools/watchdog.py` | RWKV log monitor | Phase 3 |
| Dynamic MCP registration | `tools/mcp_bridge.py` | Phase 4 |
| TTS/STT layer | `api/voice.py` | Phase 5 |

---

## 13. Success Criteria for Phase 1

Phase 1 is complete when:

1. `systemctl start jaraxxus` brings up the service cleanly
2. The UI loads at `http://nexus:8888` from any LAN device
3. "Create a file named `test.txt` with the content `hello world`" results in the file being created on disk
4. A failing task (e.g., reading a nonexistent file) triggers the retry loop and surfaces a clear error after 3 attempts
5. The agent trace panel shows live node transitions as they happen
6. Stopping llama-server shows "nexus unreachable" in the status bar without crashing the agent service

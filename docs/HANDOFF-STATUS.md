# Jaraxxus Project — Handoff Status Document

**Date:** 2026-02-19
**Last session:** Claude Opus 4.6 via Claude Code CLI
**Reason for pause:** Billing/usage issues with Anthropic platform

---

## WHAT EXISTS AND WORKS

### Codebase: COMPLETE, TESTED, STABLE
- **254 tests passing** — `source .venv/bin/activate && pytest tests/ -q`
- **101 git commits** on `master` branch
- **37 source files**, **35 test files**
- All 5 phases of development are code-complete

### Running Services (on this machine — nexus / Evo X2)
- `jaraxxus.service` — the main agent, port 8888 (HTTPS), **currently running**
- `nexus-dashboard.service` — llama-server control plane, port 7860, **currently running**
- Blackwall UI served at `https://localhost:8888`

### What Each Phase Built
| Phase | Name | What it is |
|-------|------|------------|
| 1 | The Skeleton | LangGraph agent, FastAPI SSE server, MCP tools, Blackwall UI |
| 2 | Memory Lake | LanceDB Codex (episodic memory), SQLite HistoryStore, NPUEmbedder |
| 3 | The Bicameral Mind | Multi-node architecture, Watchdog, Lifeline protocol, Capability Registry |
| 4 | The Forge | Self-modifying tool chain — agent creates its own MCP tools at runtime |
| 5 | The Awakening | Production config, systemd services, deploy scripts, context.json, voice hooks |

---

## THE ONE BLOCKING ISSUE: LLM MODEL LOADING

### What happened
The Qwen2.5-72B-Instruct model (Q4_K_M, 41GB, 12 split GGUF files) was **successfully downloaded** to `/home/taylo/models/`. However, llama-server fails to finish loading it. It loads all 81 layers into VRAM (42.7GB used of 96GB available) but then hangs indefinitely in a post-load warmup phase at ~97% CPU.

### What was tried
1. **32768 context** — hung for 27+ minutes, never became healthy
2. **8192 context** — hung for 5+ minutes, same behavior
3. **mmap=false** — same result
4. The GPU (AMD Radeon 8060S iGPU, gfx1151, Strix Halo) loads the tensors fine but the KV cache initialization appears to be the bottleneck on shared memory architecture

### What to try next
1. **Reduce context further** — try `ctx_size: 2048` or even `1024` to see if it's purely a KV allocation issue
2. **Try a smaller model first** — the Gemma 3 27B (16GB) that was already on disk should load much faster: edit `/home/taylo/nexus-dashboard/config.json`, change `model` path back to `google_gemma-3-27b-it-Q4_K_M.gguf` and `ctx_size` to `8192`
3. **Update llama.cpp** — the current build is version 7992 from Feb 10. ROCm support for gfx1151 (Strix Halo) may have improved since then
4. **Try Nemotron-Nano-30B** — discussed during session as a hybrid Mamba2/Transformer alternative. Smaller model, potentially faster load
5. **Check ROCm version** — `rocm-smi` works, but verify the ROCm runtime matches what llama.cpp was compiled against

### How to start llama-server manually (bypassing nexus-dashboard)
```bash
/home/taylo/llama.cpp/build/bin/llama-server \
  -m /home/taylo/models/qwen2.5-72b-instruct-q4_k_m-00001-of-00012.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 999 --ctx-size 2048 -t 8 --parallel 1 -fa on
```

### How to start with Gemma 3 27B instead (quick test)
```bash
/home/taylo/llama.cpp/build/bin/llama-server \
  -m /home/taylo/models/google_gemma-3-27b-it-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 999 --ctx-size 8192 -t 8 --parallel 2 -fa on
```

If using Gemma, update `/home/taylo/jaraxxus/config.json` model names to match.

---

## ONCE THE LLM IS RUNNING, THE SYSTEM IS READY

Jaraxxus auto-detects llama-server health on boot. Once `curl http://localhost:8080/health` returns 200:

```bash
sudo systemctl restart jaraxxus
# Watch the boot dashboard:
journalctl -u jaraxxus -f
# Open the UI:
# https://localhost:8888 (use 'thisisunsafe' for self-signed cert in Chrome)
```

The boot sequence will:
1. Detect llama-server running via nexus-dashboard API
2. Load Codex, HistoryStore, NPUEmbedder
3. Initialize Capability Registry + Forge Manifest
4. Check Node B (192.168.1.69) and Node C (192.168.1.27) health
5. Print the ASCII boot dashboard
6. Start serving on port 8888

---

## KEY FILE LOCATIONS

### Config (NOT in git — gitignored)
- `/home/taylo/jaraxxus/config.json` — Jaraxxus config (model URLs, node IPs)
- `/home/taylo/jaraxxus/context.json` — Environment knowledge (Riker, apartment, network)
- `/home/taylo/nexus-dashboard/config.json` — llama-server config (model path, ctx_size, GPU layers)

### Config templates (IN git)
- `/home/taylo/jaraxxus/config.example.json`
- `/home/taylo/jaraxxus/context.example.json`

### Models
- `/home/taylo/models/qwen2.5-72b-instruct-q4_k_m-*.gguf` — 12 files, 41GB total (DOWNLOADED)
- `/home/taylo/models/google_gemma-3-27b-it-Q4_K_M.gguf` — 16GB (DOWNLOADED, works as fallback)
- No kitten-tts model yet at `~/.jaraxxus/models/kitten-tts`

### Services
- `/etc/systemd/system/jaraxxus.service` — Node A (installed, enabled)
- `/etc/systemd/system/nexus-dashboard.service` — llama-server manager (installed, enabled)
- `/home/taylo/jaraxxus/services/jaraxxus-coder.service` — Node B (NOT deployed yet)
- `/home/taylo/jaraxxus/services/jaraxxus-watchdog.service` — Node C (NOT deployed yet)

### Design docs
- `docs/plans/2026-02-17-jaraxxus-phase1-design.md`
- `docs/plans/2026-02-17-jaraxxus-phase1-implementation.md`
- `docs/plans/2026-02-18-jaraxxus-phase2-memory.md`
- `docs/plans/2026-02-19-jaraxxus-phase3-design.md`
- `docs/plans/2026-02-19-jaraxxus-phase3-plan.md`
- `docs/plans/2026-02-18-jaraxxus-phase4-design.md`
- `docs/plans/2026-02-18-jaraxxus-phase4-plan.md`
- `docs/plans/2026-02-19-jaraxxus-phase5-design.md`
- `docs/plans/2026-02-19-jaraxxus-phase5-plan.md`

---

## HARDWARE

| Node | Machine | IP | Role | Status |
|------|---------|-----|------|--------|
| A | GMKTec Evo X2 | 192.168.1.20 (WiFi) | Orchestrator | Running (no LLM brain yet) |
| B | AM5 Tower / RTX 4070Ti Super | 192.168.1.69 | Coder (Qwen-Coder) | Pings OK, no service deployed |
| C | Pi 500+ | 192.168.1.27 | Watchdog (RWKV) | Pings OK, no service deployed |

- Node A: AMD Ryzen AI MAX+ 395, 32GB RAM, 96GB unified VRAM, ROCm gfx1151, NPU (XDNA2)
- SSH to all nodes: user `taylo`
- Deploy script: `bash scripts/deploy.sh` (deploys services to B and C via SSH)

---

## WHAT STILL NEEDS TO HAPPEN

1. **Get an LLM serving inference on localhost:8080** (the one blocker)
2. Restart jaraxxus.service — everything else auto-wires
3. Test chat through the Blackwall UI
4. Deploy Node B and C services (`bash scripts/deploy.sh`)
5. Download kitten-tts model for voice (optional)
6. The Riker Test (capstone: "What's Riker doing?")

---

## AUTO-MEMORY (for Claude Code sessions)

The project has auto-memory at `/home/taylo/.claude/projects/-home-taylo-jaraxxus/memory/MEMORY.md` that future Claude Code sessions will load. It contains project structure, key files, architecture notes, and workflow preferences.

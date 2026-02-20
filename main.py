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
from jaraxxus.memory.codex import CodexStore
from jaraxxus.memory.history_store import HistoryStore
from jaraxxus.memory.embedder import NPUEmbedder
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor
from jaraxxus.tools.node_b import node_b_generate, node_b_health_check
from jaraxxus.watchdog.log_streamer import LogStreamer
from jaraxxus.watchdog import watchdog_client as _wc
from jaraxxus.forge.manifest import Manifest
from jaraxxus.context import load_context, format_context_block
from jaraxxus.api.voice import init_tts, is_tts_available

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

    # Phase 5: Load environment context
    context = load_context("context.json")
    context_block = format_context_block(context)
    context_loaded = bool(context)

    log.info(f"Starting {config.identity_name} on port {config.port}")

    # Phase 5: Ensure llama-server is running via nexus-dashboard
    import httpx
    nexus_dashboard_url = "http://localhost:7860"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            status = await client.get(f"{nexus_dashboard_url}/api/status")
            dash = status.json()
            if not dash.get("server_running"):
                log.info("LLM server not running — starting via nexus-dashboard...")
                start_resp = await client.post(f"{nexus_dashboard_url}/api/server/start")
                if start_resp.status_code == 200:
                    log.info("llama-server start requested (PID: %s)", start_resp.json().get("pid"))
                    # Wait for it to become healthy
                    for i in range(30):  # up to 60 seconds
                        await asyncio.sleep(2)
                        try:
                            h = await client.get(f"{config.nexus_url.replace('/v1', '')}/health")
                            if h.status_code == 200:
                                log.info("llama-server healthy after %ds", (i + 1) * 2)
                                break
                        except Exception:
                            pass
                    else:
                        log.warning("llama-server did not become healthy within 60s — continuing anyway")
                else:
                    log.warning("Failed to start llama-server: %s", start_resp.text)
            else:
                log.info("llama-server already running (PID: %s)", dash.get("server_pid"))
    except Exception as e:
        log.warning("nexus-dashboard not available (%s) — LLM must be started manually", e)

    log.info(f"Nexus LLM: {config.nexus_url} (model: {config.model})")

    # LLM — pull active model profile from registry
    profile = config.models[config.active_model]
    log.info(f"Active model profile: '{config.active_model}' → {profile.model} @ {profile.url}")
    llm = ChatOpenAI(
        base_url=profile.url,
        api_key=profile.api_key,
        model=profile.model,
        temperature=profile.temperature,
        max_tokens=profile.max_tokens,
    )
    gen_profile = config.models.get("generator", profile)
    log.info(f"Generator model profile: 'generator' → {gen_profile.model} @ {gen_profile.url}")
    llm_gen = ChatOpenAI(
        base_url=gen_profile.url,
        api_key=gen_profile.api_key,
        model=gen_profile.model,
        temperature=gen_profile.temperature,
        max_tokens=gen_profile.max_tokens,
    )

    # Tool registry
    log.info("Initializing MCP tools...")
    tools = await build_tool_registry(use_mcp=False)  # Phase 1: direct mode
    log.info(f"Tools ready: {list(tools.keys())}")

    # Memory Lake
    log.info(f"Opening Codex at {config.codex_dir} ...")
    codex = CodexStore(path=config.codex_dir, model_name=config.embedding_model)
    log.info("Codex ready.")

    history_db_path = str(Path(config.log_dir) / "history.db")
    log.info(f"Opening HistoryStore at {history_db_path} ...")
    history_store = HistoryStore(history_db_path)
    await history_store.init()
    log.info("HistoryStore ready.")

    # Phase 3: NPU Embedder
    log.info("Initializing NPU embedder (CPU fallback if NPU unavailable)...")
    embedder = NPUEmbedder(onnx_path=None, model_name=config.embedding_model)

    # Phase 3: Capability Registry
    registry = CapabilityRegistry()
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
        log.info("Node C (Pi) reachable at %s — watchdog active", pi_url)
    else:
        log.warning("Node C (Pi) not reachable at %s — watchdog disabled", pi_url)
    log_streamer = LogStreamer(pi_url=pi_url, enabled=pi_alive)

    # Register node_b_generate and log_streamer into tools
    tools["node_b_generate"] = lambda **kw: node_b_generate(config=config, **kw)
    tools["_log_streamer"] = log_streamer

    # Phase 4: Load tool manifest
    manifest = Manifest(path="mcp_servers/manifest.json")
    log.info("Manifest loaded: %d tools (%d forged)",
             len(manifest.all_tools()),
             sum(1 for t in manifest.all_tools().values() if t.get("type") == "forged"))

    # Phase 4: Check Pi for crash recovery
    import httpx
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{pi_url}/recovery")
            if resp.status_code == 200:
                recovery = resp.json()
                if recovery.get("has_crash"):
                    crash = recovery["crash_context"]
                    log.warning("CRASH RECOVERY: %s failed due to %s",
                                crash.get("failed_tool"), crash.get("error"))
                    failed = crash.get("failed_tool")
                    if failed:
                        manifest.remove_tool(failed)
                        log.warning("Excluded crashed tool: %s", failed)
    except Exception as e:
        log.info("Pi recovery check skipped: %s", e)

    # Build app (now with registry + embedder + codex + manifest + generator)
    app = create_app(
        config=config, llm=llm, tools=tools, llm_generator=llm_gen,
        history_store=history_store, registry=registry,
        codex=codex, embedder=embedder, manifest=manifest,
    )

    # TLS — use self-signed cert if present (needed when HSTS locks the hostname to HTTPS)
    repo_root = Path(__file__).parent
    ssl_keyfile = repo_root / "cert.key"
    ssl_certfile = repo_root / "cert.pem"
    use_ssl = ssl_keyfile.exists() and ssl_certfile.exists()
    if use_ssl:
        log.info("TLS enabled (cert.pem / cert.key)")
    else:
        log.warning("No TLS cert found — serving plain HTTP")

    # Phase 4: Heartbeat background task
    async def _heartbeat_loop():
        while True:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    await client.post(f"{pi_url}/heartbeat", json={
                        "tool_count": len(manifest.all_tools()),
                    })
            except Exception:
                pass
            await asyncio.sleep(30)

    if pi_alive:
        asyncio.create_task(_heartbeat_loop())
        log.info("Pi heartbeat loop started (30s interval)")

    # Phase 5: TTS initialization
    tts_ready = init_tts()

    # Phase 5: Check Node B health for dashboard
    node_b_alive = False
    try:
        coder_profile = config.models.get("coder")
        if coder_profile:
            b_base = coder_profile.url
            if b_base.endswith("/v1"):
                b_base = b_base[:-3]
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(b_base.rstrip("/") + "/health")
                node_b_alive = r.status_code == 200
    except Exception:
        pass

    # Phase 5: Boot dashboard
    def _sym(ok): return "\u25cf" if ok else "\u25cb"
    def _st(ok, yes="ONLINE", no="OFFLINE"): return yes if ok else no
    dashboard = [
        "\u250c\u2500 JARAXXUS BOOT \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510",
        f"\u2502 Node A (Nexus)      {_sym(True)} {_st(True):<8} Evo X2 / 128GB          \u2502",
        f"\u2502 Node B (Reflex)     {_sym(node_b_alive)} {_st(node_b_alive):<8} AM5 / RTX 4070Ti Super  \u2502",
        f"\u2502 Node C (Watchdog)   {_sym(pi_alive)} {_st(pi_alive):<8} Pi 500+                 \u2502",
        f"\u2502 NPU Embedder        {_sym(True)} {'CPU':<8} {config.embedding_model:<24}\u2502",
        f"\u2502 Forge Manifest      {_sym(True)} {'LOADED':<8} {len(manifest.all_tools())} tools{' ' * 19}\u2502",
        f"\u2502 Notifications       {_sym(config.notifications.get('enabled', False))} {_st(config.notifications.get('enabled', False), 'ENABLED', 'DISABLED'):<8} ntfy.sh                 \u2502",
        f"\u2502 Voice (TTS)         {_sym(tts_ready)} {_st(tts_ready, 'READY', 'DISABLED'):<8} kitten-tts              \u2502",
        f"\u2502 Context             {_sym(context_loaded)} {_st(context_loaded, 'LOADED', 'NONE'):<8}                         \u2502",
        "\u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518",
    ]
    for line in dashboard:
        log.info(line)

    # Serve
    server_config = uvicorn.Config(
        app=app,
        host="0.0.0.0",
        port=config.port,
        log_level="info",
        ssl_keyfile=str(ssl_keyfile) if use_ssl else None,
        ssl_certfile=str(ssl_certfile) if use_ssl else None,
    )
    server = uvicorn.Server(server_config)
    try:
        await server.serve()
    finally:
        log.info("Shutting down memory stores...")
        await history_store.close()
        codex.close()


if __name__ == "__main__":
    asyncio.run(boot())

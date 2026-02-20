"""FastAPI server for Jaraxxus — SSE streaming agent API."""
from __future__ import annotations
import json
import time
import logging
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel

from jaraxxus.agent.graph import build_graph
from jaraxxus.agent.state import make_initial_state
from jaraxxus.config import Config
from jaraxxus.memory.history_store import HistoryStore
from jaraxxus.tools.registry import CapabilityRegistry, CapabilityDescriptor

_log = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str
    task_id: str | None = None


def create_app(
    config: Config,
    llm,
    tools: dict,
    llm_generator=None,
    history_store: HistoryStore | None = None,
    registry: CapabilityRegistry | None = None,
    codex=None,
    embedder=None,
    manifest=None,
    alexandria=None,
) -> FastAPI:
    app = FastAPI(title="Jaraxxus", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from jaraxxus.watchdog import watchdog_client as _wc
    from jaraxxus.lifeline.narrator import authorize_token, get_pending_token_info

    graph = build_graph(llm=llm, tools=tools, config=config, llm_generator=llm_generator,
                        codex=codex, embedder=embedder,
                        manifest=manifest, registry=registry, alexandria=alexandria)
    _history: list[dict] = []
    _start_time = time.time()

    def _event(event_type: str, data: dict) -> str:
        payload = json.dumps({"type": event_type, **data})
        return f"data: {payload}\n\n"

    @app.get("/status")
    async def status():
        nexus_ok = False
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                base = config.nexus_url
                if base.endswith("/v1"):
                    base = base[:-3]
                url = base.rstrip("/") + "/health"
                r = await client.get(url)
                nexus_ok = r.status_code == 200
        except Exception:
            pass

        # Phase 5: Check Node B and Node C health
        node_b_ok = False
        try:
            coder = config.models.get("coder")
            if coder:
                b_base = coder.url
                if b_base.endswith("/v1"):
                    b_base = b_base[:-3]
                async with httpx.AsyncClient(timeout=2.0) as client:
                    r = await client.get(b_base.rstrip("/") + "/health")
                    node_b_ok = r.status_code == 200
        except Exception:
            pass

        node_c_ok = False
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(config.node_c_url.rstrip("/") + "/health")
                node_c_ok = r.status_code == 200
        except Exception:
            pass

        # Forge stats
        forge_stats = {"total_tools": 0, "forged_tools": 0}
        if manifest is not None:
            all_t = manifest.all_tools()
            forge_stats["total_tools"] = len(all_t)
            forge_stats["forged_tools"] = sum(1 for t in all_t.values() if t.get("type") == "forged")

        active = config.models[config.active_model]
        return {
            "identity_name": config.identity_name,
            "port": config.port,
            "nexus_url": active.url,
            "nexus_reachable": nexus_ok,
            "node_b_reachable": node_b_ok,
            "node_c_reachable": node_c_ok,
            "uptime_seconds": int(time.time() - _start_time),
            "active_model": config.active_model,
            "model": active.model,
            "available_models": list(config.models.keys()),
            "forge_stats": forge_stats,
            "context_loaded": getattr(app, '_context_loaded', False),
        }

    @app.get("/history")
    async def history(limit: int = 50, offset: int = 0):
        if history_store is not None:
            return await history_store.get(limit=limit, offset=offset)
        return _history[offset: offset + limit]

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


    @app.post("/voice/speak")
    async def voice_speak(request: Request):
        from jaraxxus.api.voice import text_to_speech
        from fastapi.responses import Response, JSONResponse
        body = await request.json()
        text = body.get("text", "")
        if not text:
            return JSONResponse({"error": "No text provided"}, status_code=400)
        audio = await text_to_speech(text)
        if audio is None:
            return JSONResponse({"error": "TTS unavailable"}, status_code=503)
        return Response(content=audio, media_type="audio/wav")

    @app.post("/voice/listen")
    async def voice_listen(request: Request):
        from jaraxxus.api.voice import speech_to_text
        from fastapi.responses import JSONResponse
        try:
            audio_bytes = await request.body()
            if not audio_bytes:
                return JSONResponse({"error": "No audio provided"}, status_code=400)
                
            text = await speech_to_text(audio_bytes)
            if not text:
                return JSONResponse({"error": "Voice undecipherable"}, status_code=400)
            return {"text": text}
        except Exception as e:
            _log.error("STT endpoint error: %s", e)
            return JSONResponse({"error": "STT Transcription failed"}, status_code=500)

    @app.post("/chat")
    async def chat(req: ChatRequest):
        if history_store is not None:
            await history_store.append("user", req.message, session_id=req.task_id or "default")
        else:
            _history.append({"role": "user", "content": req.message, "timestamp": time.time()})

        async def event_stream() -> AsyncGenerator[str, None]:
            try:
                yield _event("thought", {"node": "plan", "status": "starting"})

                state = make_initial_state(req.message)
                
                render_buffer = ""
                sentence_buffer = ""
                suppress_json = False
                
                from jaraxxus.api.voice import stream_sentence_audio
                import base64
                import re
                
                final_state = state
                async for event in graph.astream_events(state, version="v2"):
                    kind = event.get("event")
                    if kind == "on_chat_model_stream":
                        chunk = event["data"]["chunk"]
                        if hasattr(chunk, "content") and isinstance(chunk.content, str) and chunk.content and not chunk.tool_calls:
                            if suppress_json:
                                continue
                                
                            render_buffer += chunk.content
                            
                            idx = render_buffer.find("```json")
                            if idx != -1:
                                suppress_json = True
                                safe_text = render_buffer[:idx]
                                render_buffer = ""
                            elif len(render_buffer) > 10:
                                safe_text = render_buffer[:-10]
                                render_buffer = render_buffer[-10:]
                            else:
                                safe_text = ""
                                
                            if safe_text:
                                yield _event("chunk", {"text": safe_text})
                                sentence_buffer += safe_text
                                
                                # Check for sentence boundaries
                                if any(punct in sentence_buffer for punct in [". ", "! ", "? ", "\n"]):
                                    match = re.search(r'([.!?]\s+|\n)', sentence_buffer)
                                    if match:
                                        s_idx = match.end()
                                        sentence = sentence_buffer[:s_idx].strip()
                                        sentence_buffer = sentence_buffer[s_idx:]
                                        if len(sentence) > 2:
                                            # Scrub asterisks from spoken sentence
                                            scrubbed_sentence = sentence.replace('*', '')
                                            wav_bytes = await stream_sentence_audio(scrubbed_sentence)
                                            if wav_bytes:
                                                yield _event("audio", {"b64": base64.b64encode(wav_bytes).decode('utf-8')})
                                                
                    elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                        final_state = event["data"].get("output", state)
                        
                # Flush final buffers
                if not suppress_json and render_buffer:
                    yield _event("chunk", {"text": render_buffer})
                    sentence_buffer += render_buffer
                    
                if sentence_buffer.strip():
                    scrubbed_sentence = sentence_buffer.strip().replace('*', '')
                    wav_bytes = await stream_sentence_audio(scrubbed_sentence)
                    if wav_bytes:
                        yield _event("audio", {"b64": base64.b64encode(wav_bytes).decode('utf-8')})

                # Emit tool results from step history
                for step in final_state.get("step_history", []):
                    yield _event("tool_result", {
                        "tool": step.get("tool"),
                        "success": step.get("success"),
                        "result": str(step.get("result", ""))[:500],
                    })

                # Determine answer
                plan = final_state.get("current_plan", [])
                if plan and plan[0].get("type") == "direct":
                    answer = plan[0].get("content", "")
                elif final_state.get("failure_counter", 0) > config.max_retries:
                    answer = (
                        f"I exhausted {config.max_retries} retry attempts. "
                        f"Last error: {final_state['step_history'][-1].get('error', 'unknown') if final_state.get('step_history') else 'unknown'}"
                    )
                else:
                    steps = len(final_state.get("step_history", []))
                    answer = f"Task complete. {steps} step(s) executed."

                if history_store is not None:
                    await history_store.append("assistant", answer, session_id=req.task_id or "default")
                else:
                    _history.append({"role": "assistant", "content": answer, "timestamp": time.time()})

                # We yield answer event with empty content since it was already streamed, or just as a closing event
                yield _event("answer", {"content": "Generation finished."})

            except Exception as e:
                _log.exception("Error in chat event stream")
                yield _event("error", {"message": str(e)})

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # Serve UI if it exists
    ui_path = Path(__file__).parent.parent.parent / "ui"
    if ui_path.exists() and any(ui_path.iterdir()):
        app.mount("/", StaticFiles(directory=str(ui_path), html=True), name="ui")

    return app

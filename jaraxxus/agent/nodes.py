"""LangGraph node implementations for the Jaraxxus state machine."""
from __future__ import annotations
import json
import logging
import uuid
from datetime import datetime
from typing import Any, Literal

_log = logging.getLogger(__name__)

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, HumanMessage

from jaraxxus.agent.state import AgentState
from jaraxxus.config import Config
from jaraxxus.identity import build_system_prompt
from jaraxxus.memory.codex import CodexStore
from jaraxxus.memory.embedder import NPUEmbedder
from jaraxxus.memory.working import WorkingMemory
from jaraxxus.watchdog import watchdog_client


class NodeFactory:
    """
    Creates bound node functions closing over LLM, tools, and config.
    Avoids global state — the factory owns the working memory and system prompt.
    """

    def __init__(
        self, llm, tools: dict, config: Config,
        llm_generator=None,
        codex: "CodexStore | None" = None,
        embedder: "NPUEmbedder | None" = None,
        manifest=None,
        registry=None,
        alexandria=None,
    ) -> None:
        self._llm = llm
        self._llm_generator = llm_generator or llm
        self._tools = tools
        self._config = config
        self._codex = codex
        self._embedder = embedder
        self._manifest = manifest
        self._registry = registry
        self._alexandria = alexandria
        self._working_memory = WorkingMemory(max_steps=config.context_window_steps)
        self._system_prompt = build_system_prompt(config.identity_name)

    # ── Ideate Node (Yang / Generator) ──────────────────────────────

    def ideate_node(self, state: AgentState) -> dict:
        """Yang Generator: Drafts highly creative, unconstrained solutions."""
        context = self._build_context(state)
        
        # We prime the generator for exhaustive lateral thinking.
        generator_prompt = (
            "You are the Yin-Yang Generator (Yang). You are an exhaustive, relentless problem-solver that thinks laterally. "
            "Your job is to draft a comprehensive plan to solve the user's task, exploring all possible avenues, evaluating edge cases, and never giving up. "
            "You act as a resilient engine of abstraction and problem-solving. "
            "For simple, direct factual questions (like 'What is 2+2?'), just provide the simple direct answer without over-complicating it. "
            "But for complex tasks requiring action, generate an exhaustive out-of-the-box strategy. "
            "Do not rely on assumed general knowledge when concrete actions or network discoveries are required. "
            "The Logic Orchestrator (Yin) will review your idea before execution."
        )
        
        sys_content = generator_prompt
        if context:
            sys_content += f"\n\nContext:\n{context}"
            
        messages = [SystemMessage(content=sys_content)]
        messages.extend(state["messages"])
        
        # Send to Generator LLM
        response = self._llm_generator.invoke(messages)
        idea = response.content if hasattr(response, "content") else str(response)
        
        _log.info("Generator drafted an idea of length %d", len(idea))
        
        # Update state with the idea (don't add to messages so it remains internal debate)
        return {"generator_idea": idea}

    # ── Plan Node (Yin / Orchestrator) ──────────────────────────────

    def plan_node(self, state: AgentState) -> dict:
        """Call LLM with full context; parse structured plan or direct answer. Evaluates generator idea."""
        context = self._build_context(state)
        idea = state.get("generator_idea", "")

        # Gemma 3 chat templates enforce strict user/assistant/user/assistant alternation.
        # We must compress consecutive messages of the same role or system messages.
        
        # 1. Start with the main system prompt + context + generator idea
        initial_system_text = self._system_prompt + "\n\n"
        if context:
            initial_system_text += f"Context:\n{context}\n\n"
            
        if idea:
            initial_system_text += (
                f"The highly motivated Generator has proposed this approach:\n\n{idea}\n\n"
                f"Review this proposal critically. You MUST output your response as a single markdown JSON block (```json ... ```).\n"
                f"If the proposal is sound and simple, output:\n```json\n{{\"type\": \"direct\", \"content\": \"the answer\"}}\n```\n"
                f"If it requires complex tool usage, output:\n```json\n{{\"type\": \"plan\", \"steps\": [{{...}}]}}\n```\n"
                f"If the proposal is completely flawed, output:\n```json\n{{\"type\": \"reject\", \"reason\": \"your critique\"}}\n```\n\n"
            )
            
        formatted_messages = [SystemMessage(content=initial_system_text)]
        
        # 2. Process conversation history, maintaining separate roles
        for m in state["messages"]:
            if isinstance(m, SystemMessage):
                continue
            if isinstance(m, AIMessage):
                formatted_messages.append(AIMessage(content=str(m.content)))
            else:
                formatted_messages.append(HumanMessage(content=str(m.content)))
                
        # If the last message was assistant, we need a final user prompt to trigger the generation
        if not formatted_messages or isinstance(formatted_messages[-1], AIMessage):
            formatted_messages.append(HumanMessage(content="Now, provide your JSON response analyzing the above:"))

        # Debug dump
        with open("orchestrator_payload.json", "w") as f:
            f.write(json.dumps([m.model_dump() for m in formatted_messages], indent=2))

        response = self._llm.invoke(formatted_messages)
        content = response.content if hasattr(response, "content") else str(response)

        plan = self._parse_plan(content)

        intent_class = ""
        if self._embedder is not None:
            try:
                intent_class, _ = self._embedder.classify_intent(_extract_user_message(state))
            except Exception as e:
                _log.debug("Intent classification failed: %s", e)

        return {
            "current_plan": plan,
            "task_id": str(uuid.uuid4()),
            "failure_counter": 0,
            "active_step_index": 0,
            "intent_class": intent_class,
            "messages": list(state["messages"]) + [AIMessage(content=content)],
        }

    def _parse_plan(self, content: str) -> list[dict]:
        """Parse LLM response into a plan list. Falls back to direct answer on parse failure."""
        _log.info(f"DEBUG RAW CONTENT: {repr(content)}")
        
        # Extract markdown JSON block if present
        if "```json" in content:
            start = content.find("```json") + 7
            end = content.find("```", start)
            if end != -1:
                content = content[start:end].strip()
                
        try:
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end > start:
                json_str = content[start:end]
                data = json.loads(json_str)
                if isinstance(data, list):
                    return data
                if data.get("type") in ["direct", "reject"]:
                    return [data]
                if data.get("type") == "plan":
                    return data.get("steps", [])
                return [{"type": "direct", "content": content}]
        except (json.JSONDecodeError, ValueError):
            pass
        return [{"type": "direct", "content": content}]

    def _build_context(self, state: AgentState) -> str:
        parts = []
        summary = self._working_memory.get_chapter_summary()
        if summary:
            parts.append(f"Previous work summary: {summary}")
        recent = self._working_memory.get_recent_steps()
        if recent:
            parts.append(f"Recent steps: {json.dumps(recent[-3:])}")
        if state.get("failure_counter", 0) > 0:
            parts.append(
                f"IMPORTANT: {state['failure_counter']} attempt(s) failed. "
                "Mutate your approach structurally — not just in wording."
            )
        if self._codex is not None:
            try:
                lessons = _run_async(self._codex.query_similar(
                    _extract_user_message(state), top_k=self._config.codex_top_k
                ))
                if lessons:
                    parts_codex = [
                        f"- Task: {l['task_description']}\n"
                        f"  Solution: {l['solution_summary']}\n"
                        f"  Tools: {', '.join(l['tools_used'])}"
                        for l in lessons
                    ]
                    parts.append("Past experience:\n" + "\n".join(parts_codex))
            except Exception as e:
                _log.warning("Codex query failed: %s", e)
                
        if self._alexandria is not None:
            try:
                docs = _run_async(self._alexandria.query(
                    _extract_user_message(state), top_k=2
                ))
                if docs:
                    parts_docs = [
                        f"- Source: {d['source']}\n  Content: {d['content'][:1500]}..."
                        for d in docs
                    ]
                    parts.append("Alexandria Knowledge Base Context:\n" + "\n".join(parts_docs))
            except Exception as e:
                _log.warning("Alexandria query failed: %s", e)
                
        intent = state.get("intent_class", "")
        if intent:
            parts.append(f"NPU pre-classification: {intent} — routing hint active.")
        return "\n".join(parts)

    # ── Delegate Node ─────────────────────────────────────────────

    def delegate_node(self, state: AgentState) -> str:
        """Pure router — returns edge label. No LLM calls."""
        plan = state.get("current_plan", [])
        if not plan:
            return "end"
        ptype = plan[0].get("type")
        if ptype == "direct":
            return "end"
        if ptype == "reject":
            # The Orchestrator rejected the idea. Add the rejection to messages and loop back to ideate.
            reason = plan[0].get("reason", "Rejected by Orchestrator")
            _log.info(f"Orchestrator rejected generator idea: {reason}")
            # To actually feedback, we'd append to messages, but for now we'll just increment failure counter
            # The proper way is updating the messages in the graph state, but we can't do that safely from router.
            # We'll rely on the reflect_node handling failure_counters, or here just return "ideate" to retry immediately.
            return "ideate"
            
        idx = state.get("active_step_index", 0)
        if idx >= len(plan):
            return "end"
        # Phase 4: Check if the tool exists — if not, route to forge
        step = plan[idx]
        tool_name = step.get("tool")
        if tool_name and tool_name not in self._tools:
            return "forge"
        return "execute"

    # ── Execute Node ──────────────────────────────────────────────

    async def execute_node(self, state: AgentState) -> dict:
        """Call the tool specified in the current plan step."""
        plan = state["current_plan"]
        idx = state["active_step_index"]
        step = plan[idx]

        tool_name = step.get("tool")
        raw_args = step.get("args", {})
        args = raw_args if isinstance(raw_args, dict) else {}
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
        return {"step_history": list(state["step_history"]) + [step_record]}

    # ── Forge Node ───────────────────────────────────────────────

    async def forge_node(self, state: AgentState) -> dict:
        """The Forge — create or extend a tool that doesn't exist yet."""
        from jaraxxus.forge.spec import ToolSpec, validate_spec
        from jaraxxus.forge.builder import build_tool_code
        from jaraxxus.forge.validator import validate_tool_code
        from jaraxxus.forge.persister import persist_tool

        plan = state["current_plan"]
        idx = state["active_step_index"]
        step = plan[idx]
        tool_name = step.get("tool", "unknown")

        def _forge_fail(error: str) -> dict:
            record = {
                "step": "forge", "tool": tool_name,
                "result": {"success": False, "error": error},
                "success": False, "error": error,
                "timestamp": datetime.now().isoformat(),
            }
            self._working_memory.add_step(record)
            return {"step_history": list(state.get("step_history", [])) + [record]}

        # Phase 4: Research phase — query Alexandria + Codex for context
        reference_context = ""
        if self._alexandria is not None:
            try:
                from jaraxxus.memory.alexandria import AlexandriaStore
                docs = await self._alexandria.query(tool_name, top_k=2)
                if docs:
                    reference_context = "\n\nCached documentation:\n" + "\n".join(
                        d["content"][:800] for d in docs
                    )
                    _log.info("Forge: Alexandria hit for '%s' (%d docs)", tool_name, len(docs))
            except Exception as e:
                _log.debug("Alexandria query failed: %s", e)

        codex_context = ""
        if self._codex is not None:
            try:
                from jaraxxus.agent.nodes import _run_async
                lessons = _run_async(self._codex.query_similar(
                    f"forge tool: {tool_name}", top_k=2
                ))
                if lessons:
                    codex_context = "\n\nPast experience with similar tools:\n" + "\n".join(
                        f"- {l['task_description']}: {l['solution_summary']}" for l in lessons
                    )
            except Exception as e:
                _log.debug("Codex query for forge context failed: %s", e)

        # Ask the LLM to produce a tool spec
        spec_prompt = (
            f"You need to create a tool called '{tool_name}'. "
            f"The plan step is: {json.dumps(step)}\n"
            f"{reference_context}{codex_context}\n"
            f"Output a JSON tool spec with keys: name, description, functions "
            f"(list of {{name, description, args, returns}}), dependencies, "
            f"test_inputs, constraints.\n"
            f"Output ONLY valid JSON."
        )
        messages = [SystemMessage(content=self._system_prompt)]
        messages.append(SystemMessage(content=spec_prompt))
        response = self._llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # Parse spec
        try:
            start = content.find("{")
            end = content.rfind("}") + 1
            spec_dict = json.loads(content[start:end])
            spec = ToolSpec.from_dict(spec_dict)
        except Exception as e:
            return _forge_fail(f"Spec parse failed: {e}")

        errors = validate_spec(spec)
        if errors:
            return _forge_fail(f"Spec invalid: {errors}")

        # Build code via Node B
        code = await build_tool_code(spec, self._config)
        if code is None:
            return _forge_fail("Node B code generation failed")

        # Validate in sandbox
        validation = await validate_tool_code(code, test_inputs=spec.test_inputs)
        if not validation["valid"]:
            return _forge_fail(f"Validation failed: {validation['error']}")

        # Persist and register
        if self._manifest is not None and self._registry is not None:
            persist_result = await persist_tool(
                spec=spec, code=code,
                manifest=self._manifest, registry=self._registry,
            )
        else:
            persist_result = {"success": True, "path": "<in-memory>"}

        # Dynamically import and register the tool functions
        if persist_result.get("path") and persist_result["path"] != "<in-memory>":
            try:
                import importlib.util
                server_path = persist_result["path"]
                mod_spec = importlib.util.spec_from_file_location(spec.name, server_path)
                module = importlib.util.module_from_spec(mod_spec)
                mod_spec.loader.exec_module(module)
                for func in spec.functions:
                    fn = getattr(module, func.name, None)
                    if fn is not None:
                        self._tools[func.name] = fn
                # Also register under the tool_name the plan used
                if spec.functions:
                    first_fn = getattr(module, spec.functions[0].name, None)
                    if first_fn is not None:
                        self._tools[tool_name] = first_fn
            except Exception as e:
                _log.warning("Forge: tool import failed after persist: %s", e)

        _log.info("Forge complete: %s with functions %s",
                  spec.name, [f.name for f in spec.functions])

        record = {
            "step": "forge", "tool": tool_name,
            "result": {"success": True, "forged": spec.name,
                       "functions": [f.name for f in spec.functions]},
            "success": True, "error": "",
            "timestamp": datetime.now().isoformat(),
        }
        self._working_memory.add_step(record)
        return {"step_history": list(state.get("step_history", [])) + [record]}

    # ── Reflect Node ──────────────────────────────────────────────

    def reflect_node(self, state: AgentState) -> tuple[str, dict]:
        """
        Evaluate last step. Returns (route, state_updates).
        Routes: "delegate" (next step), "plan" (retry), "lifeline" (escalate), "end" (complete)
        """
        # Check for watchdog alerts — must drain before any early returns
        pending_alerts = watchdog_client.get_and_clear_alerts()

        history = state.get("step_history", [])
        if not history:
            return "end", {}

        last = history[-1]
        failure_counter = state.get("failure_counter", 0)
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

        if last["success"]:
            plan = state.get("current_plan", [])
            next_idx = state["active_step_index"] + 1
            if next_idx >= len(plan):
                # Plan complete — flush working memory chapter
                self._working_memory.force_chapter()
                if self._codex is not None:
                    try:
                        tools_used = list({s.get("tool", "") for s in history if s.get("tool")})
                        _run_async(self._codex.store_lesson(
                            task_description=_extract_user_message(state),
                            solution_summary=f"Completed {len(history)} step(s) using: {', '.join(tools_used) or 'no tools'}.",
                            tools_used=tools_used,
                            step_count=len(history),
                        ))
                    except Exception as e:
                        _log.warning("Codex store_lesson failed: %s", e)
                return "end", {
                    "active_step_index": next_idx,
                    "context_summary": self._working_memory.get_chapter_summary(),
                    "failure_counter": 0
                }
            return "delegate", {"active_step_index": next_idx, "failure_counter": 0}
        else:
            new_counter = failure_counter + 1
            if new_counter >= 3:
                _log.warning("Task isolated 3 recurrent failures. Escalating to Gemini CLI Lifeline.")
                return "lifeline", {"failure_counter": new_counter}
            
            # Strike 1 & 2: Restore snapshot automatically and retry
            _log.info(f"Task failure {new_counter}/3 — Executing Watchdog Snapshot Restore...")
            try:
                import httpx
                # Ping the Node C API to restore the known-good code/tools snapshot
                _run_async(httpx.AsyncClient().get(
                    "http://192.168.1.27:8082/recovery", timeout=5.0
                ))
            except Exception as e:
                _log.error(f"Snapshot restore failed: {e}")
                
            return "delegate", {
                "failure_counter": new_counter, 
                "watchdog_alerts": [{"alert": f"Strike {new_counter} Recovered — Code Reverted.", "confidence": 1.0}]
            }

    # ── Lifeline Node ──────────────────────────────────────────────

    async def lifeline_node(self, state: AgentState) -> dict:
        """Escalating lifeline: Strike 3 → Antigravity (Gemini CLI) → Strike 4 → Narrator (User-Gated)."""
        from jaraxxus.lifeline.antigravity import invoke_antigravity
        from jaraxxus.lifeline.narrator import (
            create_authorization_token, wait_for_authorization, invoke_narrator,
        )
        from jaraxxus.notify import notify

        history = state.get("step_history", [])
        task_desc = _extract_user_message(state)
        n_cfg = self._config.notifications
        failure_counter = state.get("failure_counter", 0)

        async def _notify(title, body, severity, url=None):
            if n_cfg.get("enabled", True):
                try:
                    await notify(title, body, severity=severity, url=url,
                                 ntfy_url=n_cfg.get("ntfy_url", "https://ntfy.sh"),
                                 ntfy_topic=n_cfg.get("ntfy_topic", "jaraxxus"))
                except Exception as e:
                    _log.warning("Notify failed (non-fatal): %s", e)

        # ── Strike 3: Antigravity (Gemini CLI) ───────────────────────────────────
        if failure_counter == 3:
            _log.info("Lifeline L3: invoking Antigravity (Gemini CLI)")
            await _notify(
                "GeminiCLI Insight Consulted",
                f"3 Consecutive Failures. Escalating to Gemini CLI.\nTask: {task_desc[:100]}",
                "alert",
            )
            ag_prompt = (
                f"I am a local autonomous agent that has failed to complete a task after multiple "
                f"attempts and snapshot restores. Task: {task_desc}\n\n"
                f"Last errors:\n" +
                "\n".join(f"- {h.get('error', 'unknown')}" for h in history[-3:]) +
                "\n\nProvide a concrete, structural insight on where my logic is failing without writing the code."
            )
            ag_output = await invoke_antigravity(ag_prompt)
            if ag_output:
                _log.info("Lifeline L3 succeeded — replanning with Antigravity guidance")
                return {
                    "lifeline_level": 3, "failure_counter": 3,
                    "context_summary": f"[GeminiCLI Insight] {ag_output[:400]}",
                    "_lifeline_route": "plan",
                }

        # ── Strike 4: Narrator (User-Gated Claude Code) ────────────────────────
        _log.info("Lifeline L4: preparing Claude Code Authorization request via Narrator")
        narrator_prompt = (
            f"JARAXXUS CRITICAL LIFELINE REQUEST\n\n"
            f"Task: {task_desc}\n\n"
            f"All local attempts, snapshot restores, and local AI consultations failed.\n"
            f"Errors:\n" +
            "\n".join(f"  {i+1}. {h.get('error','?')}" for i, h in enumerate(history[-5:])) +
            "\n\nInvoke a Claude Code human-in-the-loop terminal override to solve."
        )
        token = create_authorization_token(narrator_prompt, expires_in=600)
        auth_url = f"http://nexus:{self._config.port}/lifeline/authorize?t={token}"
        await _notify(
            "CLAUDE CODE AUTHORIZATION REQUESTED",
            f"Task: {task_desc[:100]}\nAttempts: {failure_counter}\n"
            f"Last error: {history[-1].get('error','none') if history else 'none'}\n"
            f"Requires manual UI approval! Expires in 10 minutes.",
            "critical",
            url=auth_url,
        )
        authorized = await wait_for_authorization(token, poll_interval=2.0)
        if authorized:
            narrator_output = await invoke_narrator(narrator_prompt)
            if narrator_output:
                _log.info("Lifeline L4 Claude Code override completed — replanning")
                return {
                    "lifeline_level": 4, "failure_counter": 0,
                    "context_summary": f"[Claude Code Override] {narrator_output[:300]}",
                    "_lifeline_route": "plan",
                }

        # All lifelines exhausted
        _log.error("All lifelines exhausted for: %s", task_desc[:100])
        await _notify(
            "Task Failed — All Escapes Exhausted",
            f"Task: {task_desc[:100]}\nHuman review absolutely required.",
            "critical",
        )
        return {"lifeline_level": 4, "_lifeline_route": "end"}


def _extract_user_message(state: AgentState) -> str:
    """Extract the first HumanMessage content from state messages."""
    for msg in state.get("messages", []):
        if hasattr(msg, "content") and msg.__class__.__name__ == "HumanMessage":
            return msg.content
    return "unknown task"


def _run_async(coro):
    """Run async coroutine from synchronous context (plan_node / reflect_node).

    Handles three cases:
      1. Event loop already running (e.g. inside pytest-asyncio) → thread offload
      2. No running loop, loop is alive → run_until_complete
      3. No loop / closed loop → asyncio.run (creates a fresh loop)
    """
    import asyncio
    import concurrent.futures

    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        # Running inside an async context (e.g. pytest-asyncio) — offload to a thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result()

    try:
        if loop is not None and not loop.is_closed():
            return loop.run_until_complete(coro)
    except RuntimeError:
        pass

    return asyncio.run(coro)

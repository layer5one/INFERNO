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

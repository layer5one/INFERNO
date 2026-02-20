from __future__ import annotations
import uuid
from typing import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage


class AgentState(TypedDict):
    messages: list[BaseMessage]
    current_plan: list[dict]
    step_history: list[dict]
    failure_counter: int
    context_summary: str
    task_id: str
    active_step_index: int
    watchdog_alerts: list[dict]  # Phase 3: alerts from Node C
    lifeline_level: int           # Phase 3: current escalation level (0–4)
    intent_class: str             # Phase 3: NPU pre-classification result
    generator_idea: str           # Phase 3 Dual-LLM: The idea drafted by the Generator node


def make_initial_state(user_message: str) -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=user_message)],
        current_plan=[],
        step_history=[],
        failure_counter=0,
        context_summary="",
        task_id=str(uuid.uuid4()),
        active_step_index=0,
        watchdog_alerts=[],
        lifeline_level=0,
        intent_class="",
        generator_idea="",
    )

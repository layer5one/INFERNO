"""Assembles the Jaraxxus LangGraph StateGraph."""
from __future__ import annotations
import threading

from langgraph.graph import StateGraph, END

from jaraxxus.agent.nodes import NodeFactory
from jaraxxus.agent.state import AgentState
from jaraxxus.config import Config


def build_graph(llm, tools: dict, config: Config, llm_generator=None,
                codex=None, embedder=None,
                manifest=None, registry=None, alexandria=None):
    """
    Build and compile the Jaraxxus state machine.

    Flow: plan (Yang/Ideate) → evaluate (Yin/Orchestrator) → delegate (conditional) → execute / forge → reflect (conditional)
                                                                 ↓
                                                             lifeline (conditional)
    """
    factory = NodeFactory(llm=llm, tools=tools, config=config, llm_generator=llm_generator,
                          codex=codex, embedder=embedder,
                          manifest=manifest, registry=registry, alexandria=alexandria)

    # reflect_node returns (route, updates) but LangGraph nodes must return only updates.
    # We split the return: cache the route and failure_counter, return only updates.
    _route_cache: dict[str, str] = {}
    _failure_cache: dict[str, int] = {}
    _cache_lock = threading.RLock()

    def reflect_node_wrapper(state: AgentState) -> dict:
        route, updates = factory.reflect_node(state)
        with _cache_lock:
            _route_cache[state["task_id"]] = route
            # Cache the failure_counter from updates so plan_node wrapper can restore it
            if "failure_counter" in (updates or {}):
                _failure_cache[state["task_id"]] = updates["failure_counter"]
            else:
                _failure_cache.pop(state["task_id"], None)
        return updates if updates else {}

    def reflect_router(state: AgentState) -> str:
        with _cache_lock:
            return _route_cache.pop(state["task_id"], "end")

    def plan_node_wrapper(state: AgentState) -> dict:
        """Wrap plan_node to restore failure_counter when entering from a reflect→plan retry."""
        updates = factory.plan_node(state)
        with _cache_lock:
            cached_failures = _failure_cache.pop(state["task_id"], None)
        # If reflect cached a failure_counter (meaning we're in a retry), restore it.
        # plan_node resets failure_counter to 0 for a clean new plan, but the graph
        # must carry forward the accumulated failure count so callers can observe it.
        if cached_failures is not None:
            updates["failure_counter"] = cached_failures
        return updates

    async def lifeline_node_wrapper(state: AgentState) -> dict:
        updates = await factory.lifeline_node(state)
        route = updates.pop("_lifeline_route", "end")
        with _cache_lock:
            _route_cache[f"{state['task_id']}:lifeline"] = route
        return updates

    def lifeline_router(state: AgentState) -> str:
        with _cache_lock:
            return _route_cache.pop(f"{state['task_id']}:lifeline", "end")

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("ideate", factory.ideate_node)
    graph.add_node("plan", plan_node_wrapper)
    graph.add_node("execute", factory.execute_node)
    graph.add_node("forge", factory.forge_node)
    graph.add_node("reflect", reflect_node_wrapper)
    graph.add_node("lifeline", lifeline_node_wrapper)

    # Entry point is now ideate (the Generator drafting the idea)
    graph.set_entry_point("ideate")
    
    # ideate always goes to plan (Orchestrator evaluation)
    graph.add_edge("ideate", "plan")

    # plan → conditional (delegate logic or loop back if rejected)
    graph.add_conditional_edges(
        "plan",
        factory.delegate_node,
        {"ideate": "ideate", "execute": "execute", "forge": "forge", "end": END},
    )

    # execute always goes to reflect
    graph.add_edge("execute", "reflect")

    # forge always goes to reflect (so retry logic applies to failed forges)
    graph.add_edge("forge", "reflect")

    # reflect → conditional
    graph.add_conditional_edges(
        "reflect",
        reflect_router,
        # "delegate" means "go back to plan/execute for the next step"
        # "ideate" means "replan from scratch (retry via Generator)"
        # "lifeline" means "escalate to lifeline node"
        {"delegate": "ideate", "plan": "ideate", "end": END, "lifeline": "lifeline"},
    )

    graph.add_conditional_edges(
        "lifeline",
        lifeline_router,
        {"plan": "ideate", "end": END},
    )

    return graph.compile()

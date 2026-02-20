"""Integration tests for the Forge within the agent graph."""
import pytest
from unittest.mock import AsyncMock, MagicMock


def test_delegate_detects_missing_tool():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(
        llm=MagicMock(), tools={}, config=Config(),
    )
    state = {
        "current_plan": [{"step": 1, "tool": "nonexistent_tool", "args": {}}],
        "active_step_index": 0,
        "messages": [],
    }
    route = factory.delegate_node(state)
    assert route == "forge"


def test_delegate_routes_existing_tool_to_execute():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(
        llm=MagicMock(), tools={"read_file": AsyncMock()}, config=Config(),
    )
    state = {
        "current_plan": [{"step": 1, "tool": "read_file", "args": {}}],
        "active_step_index": 0,
        "messages": [],
    }
    route = factory.delegate_node(state)
    assert route == "execute"


def test_delegate_still_returns_end_for_direct():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.config import Config
    factory = NodeFactory(llm=MagicMock(), tools={}, config=Config())
    state = {
        "current_plan": [{"type": "direct", "content": "hello"}],
        "active_step_index": 0,
        "messages": [],
    }
    assert factory.delegate_node(state) == "end"


def test_graph_has_forge_node():
    from jaraxxus.agent.graph import build_graph
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    graph = build_graph(llm=MagicMock(), tools={}, config=Config())
    node_names = list(graph.get_graph().nodes.keys())
    assert "forge" in node_names

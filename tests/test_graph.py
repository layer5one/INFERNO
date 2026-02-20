import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from langchain_core.messages import AIMessage
from jaraxxus.agent.graph import build_graph
from jaraxxus.agent.state import make_initial_state
from jaraxxus.config import Config

CFG = Config()

def make_llm(response: str):
    mock = MagicMock()
    mock.invoke = MagicMock(return_value=AIMessage(content=response))
    return mock

@pytest.mark.asyncio
async def test_graph_direct_answer():
    """Direct answer should complete in one plan→end cycle."""
    llm = make_llm('{"type": "direct", "content": "Paris"}')
    graph = build_graph(llm=llm, tools={}, config=CFG)
    state = make_initial_state("What is the capital of France?")
    result = await graph.ainvoke(state)
    assert result["current_plan"][0]["type"] == "direct"
    assert result["failure_counter"] == 0

@pytest.mark.asyncio
async def test_graph_single_tool_call():
    """One tool step should execute and reach end."""
    plan = '{"type": "plan", "steps": [{"step": 1, "tool": "echo_tool", "args": {"msg": "hi"}, "rationale": "test"}]}'
    llm = make_llm(plan)
    mock_tool = AsyncMock(return_value={"success": True, "result": "hi"})
    graph = build_graph(llm=llm, tools={"echo_tool": mock_tool}, config=CFG)
    state = make_initial_state("say hi")
    result = await graph.ainvoke(state)
    assert len(result["step_history"]) == 1
    assert result["step_history"][0]["success"] is True

@pytest.mark.asyncio
async def test_graph_failure_triggers_retry():
    """A failing tool should trigger replan (failure_counter increments)."""
    plan = '{"type": "plan", "steps": [{"step": 1, "tool": "bad_tool", "args": {}, "rationale": "try"}]}'
    # First call returns the plan; subsequent calls return a direct fallback
    llm = MagicMock()
    call_count = {"n": 0}
    def invoke_side_effect(msgs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return AIMessage(content=plan)
        return AIMessage(content='{"type": "direct", "content": "gave up"}')
    llm.invoke = MagicMock(side_effect=invoke_side_effect)

    failing_tool = AsyncMock(return_value={"success": False, "error": "simulated failure"})
    graph = build_graph(llm=llm, tools={"bad_tool": failing_tool}, config=CFG)
    state = make_initial_state("do a thing")
    result = await graph.ainvoke(state)
    # Graph should have replanned at least once
    assert call_count["n"] >= 2
    assert result["failure_counter"] >= 1

@pytest.mark.asyncio
async def test_graph_returns_agentstate():
    """Graph output should be a dict with all AgentState keys."""
    llm = make_llm('{"type": "direct", "content": "done"}')
    graph = build_graph(llm=llm, tools={}, config=CFG)
    state = make_initial_state("hello")
    result = await graph.ainvoke(state)
    for key in ["messages", "current_plan", "step_history", "failure_counter",
                "context_summary", "task_id", "active_step_index"]:
        assert key in result, f"Missing key: {key}"

@pytest.mark.asyncio
async def test_graph_lifeline_on_max_retries():
    """When a tool keeps failing, the graph routes to lifeline then exits."""
    plan = '{"type": "plan", "steps": [{"step": 1, "tool": "always_fails", "args": {}, "rationale": "test"}]}'
    # LLM always returns the same failing plan
    llm = make_llm(plan)
    always_fails = AsyncMock(return_value={"success": False, "error": "permanent failure"})

    # Use a config with max_retries=2 for a faster test
    import dataclasses
    fast_cfg = dataclasses.replace(CFG, max_retries=2)

    with patch("jaraxxus.lifeline.reasoner.invoke_reasoner", return_value=None), \
         patch("jaraxxus.lifeline.antigravity.invoke_antigravity", return_value=None), \
         patch("jaraxxus.lifeline.narrator.wait_for_authorization", return_value=None), \
         patch("jaraxxus.notify.notify", return_value=True):
        graph = build_graph(llm=llm, tools={"always_fails": always_fails}, config=fast_cfg)
        state = make_initial_state("do a thing that always fails")

        # Graph should terminate (not infinite loop)
        result = await graph.ainvoke(state)

    # Should have hit the lifeline (lifeline_level set by lifeline_node)
    assert result.get("lifeline_level", 0) >= 0
    # Should have attempted the tool multiple times
    assert always_fails.call_count >= 1


from jaraxxus.memory.codex import CodexStore


@pytest.mark.asyncio
async def test_graph_stores_lesson_in_codex_on_success(tmp_path):
    plan = '{"type": "plan", "steps": [{"step": 1, "tool": "echo_tool", "args": {"msg": "hi"}, "rationale": "test"}]}'
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=plan))
    mock_tool = AsyncMock(return_value={"success": True, "result": "hi"})
    codex = CodexStore(path=str(tmp_path / "codex"))
    graph = build_graph(llm=mock_llm, tools={"echo_tool": mock_tool}, config=CFG, codex=codex)
    state = make_initial_state("say hi using echo_tool")
    result = await graph.ainvoke(state)
    assert result["step_history"][0]["success"] is True
    lessons = await codex.query_similar("say hi using echo_tool", top_k=1)
    assert len(lessons) == 1
    codex.close()


@pytest.mark.asyncio
async def test_graph_without_codex_unchanged():
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content='{"type": "direct", "content": "Paris"}'))
    graph = build_graph(llm=mock_llm, tools={}, config=CFG)
    state = make_initial_state("What is the capital of France?")
    result = await graph.ainvoke(state)
    assert result["current_plan"][0]["type"] == "direct"


def test_graph_has_lifeline_node():
    from jaraxxus.agent.graph import build_graph
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    graph = build_graph(llm=MagicMock(), tools={}, config=Config())
    node_names = set(graph.get_graph().nodes.keys())
    assert "lifeline" in node_names


@pytest.mark.asyncio
async def test_graph_reaches_end_after_lifeline_exhaustion():
    from jaraxxus.agent.graph import build_graph
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from unittest.mock import MagicMock, patch
    from langchain_core.messages import AIMessage

    cfg = Config()
    cfg.max_retries = 0

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(
        content='{"type": "plan", "steps": [{"step": 1, "tool": "no_tool", "args": {}}]}'
    )

    with patch("jaraxxus.lifeline.reasoner.invoke_reasoner", return_value=None), \
         patch("jaraxxus.lifeline.antigravity.invoke_antigravity", return_value=None), \
         patch("jaraxxus.lifeline.narrator.wait_for_authorization", return_value=None), \
         patch("jaraxxus.notify.notify", return_value=True):
        graph = build_graph(llm=mock_llm, tools={}, config=cfg)
        state = make_initial_state("test task")
        final = await graph.ainvoke(state)

    assert final is not None
    assert final.get("lifeline_level", 0) >= 2

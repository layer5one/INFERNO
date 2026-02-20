import pytest
from unittest.mock import AsyncMock, MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from jaraxxus.agent.state import make_initial_state
from jaraxxus.agent.nodes import NodeFactory
from jaraxxus.config import Config

CFG = Config()

def make_factory(llm_response: str, tools: dict | None = None):
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=llm_response))
    return NodeFactory(llm=mock_llm, tools=tools or {}, config=CFG)


# ── plan_node tests ──────────────────────────────────────────────

def test_plan_node_direct_answer():
    factory = make_factory('{"type": "direct", "content": "The sky is blue."}')
    state = make_initial_state("What color is the sky?")
    updates = factory.plan_node(state)
    assert updates["current_plan"][0]["type"] == "direct"
    assert updates["failure_counter"] == 0

def test_plan_node_tool_plan():
    plan_json = '{"type": "plan", "steps": [{"step": 1, "tool": "read_file", "args": {"path": "/tmp/x"}, "rationale": "check"}]}'
    factory = make_factory(plan_json)
    state = make_initial_state("Read the file /tmp/x")
    updates = factory.plan_node(state)
    assert len(updates["current_plan"]) == 1
    assert updates["current_plan"][0]["tool"] == "read_file"

def test_plan_node_bad_json_falls_back_to_direct():
    factory = make_factory("Sure, I can help with that!")
    state = make_initial_state("Do a thing")
    updates = factory.plan_node(state)
    assert updates["current_plan"][0]["type"] == "direct"
    assert "Sure" in updates["current_plan"][0]["content"]

def test_plan_node_resets_counter_and_index():
    factory = make_factory('{"type": "direct", "content": "done"}')
    state = make_initial_state("x")
    state["failure_counter"] = 3
    state["active_step_index"] = 5
    updates = factory.plan_node(state)
    assert updates["failure_counter"] == 0
    assert updates["active_step_index"] == 0

def test_plan_node_appends_to_messages():
    factory = make_factory('{"type": "direct", "content": "hi"}')
    state = make_initial_state("hello")
    updates = factory.plan_node(state)
    assert len(updates["messages"]) == 2  # original + AI response


# ── delegate_node tests ──────────────────────────────────────────

def test_delegate_direct_routes_to_end():
    factory = make_factory("")
    state = make_initial_state("hello")
    state["current_plan"] = [{"type": "direct", "content": "hi"}]
    assert factory.delegate_node(state) == "end"

def test_delegate_tool_routes_to_execute():
    factory = make_factory("", tools={"read_file": AsyncMock()})
    state = make_initial_state("hello")
    state["current_plan"] = [{"step": 1, "tool": "read_file", "args": {}}]
    state["active_step_index"] = 0
    assert factory.delegate_node(state) == "execute"

def test_delegate_exhausted_plan_routes_to_end():
    factory = make_factory("")
    state = make_initial_state("hello")
    state["current_plan"] = [{"step": 1, "tool": "read_file", "args": {}}]
    state["active_step_index"] = 1  # past end
    assert factory.delegate_node(state) == "end"

def test_delegate_empty_plan_routes_to_end():
    factory = make_factory("")
    state = make_initial_state("hello")
    state["current_plan"] = []
    assert factory.delegate_node(state) == "end"


# ── execute_node tests ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_execute_node_success():
    mock_tool = AsyncMock(return_value={"success": True, "content": "file data"})
    factory = make_factory("", tools={"read_file": mock_tool})
    state = make_initial_state("read it")
    state["current_plan"] = [{"step": 1, "tool": "read_file", "args": {"path": "/tmp/x"}}]
    state["active_step_index"] = 0
    updates = await factory.execute_node(state)
    assert len(updates["step_history"]) == 1
    assert updates["step_history"][0]["success"] is True
    assert updates["step_history"][0]["tool"] == "read_file"

@pytest.mark.asyncio
async def test_execute_node_unknown_tool():
    factory = make_factory("", tools={})
    state = make_initial_state("blah")
    state["current_plan"] = [{"step": 1, "tool": "nonexistent", "args": {}}]
    state["active_step_index"] = 0
    updates = await factory.execute_node(state)
    assert updates["step_history"][0]["success"] is False
    assert "nonexistent" in updates["step_history"][0]["error"]

@pytest.mark.asyncio
async def test_execute_node_tool_exception_handled():
    mock_tool = AsyncMock(side_effect=RuntimeError("tool crashed"))
    factory = make_factory("", tools={"exploding_tool": mock_tool})
    state = make_initial_state("blah")
    state["current_plan"] = [{"step": 1, "tool": "exploding_tool", "args": {}}]
    state["active_step_index"] = 0
    updates = await factory.execute_node(state)
    assert updates["step_history"][0]["success"] is False
    assert "tool crashed" in updates["step_history"][0]["error"]

@pytest.mark.asyncio
async def test_execute_node_appends_to_existing_history():
    mock_tool = AsyncMock(return_value={"success": True})
    factory = make_factory("", tools={"t": mock_tool})
    state = make_initial_state("x")
    state["step_history"] = [{"step": 0, "tool": "old", "success": True}]
    state["current_plan"] = [{"step": 1, "tool": "t", "args": {}}]
    state["active_step_index"] = 0
    updates = await factory.execute_node(state)
    assert len(updates["step_history"]) == 2

@pytest.mark.asyncio
async def test_execute_node_updates_working_memory():
    """execute_node must call working_memory.add_step to record the step."""
    mock_tool = AsyncMock(return_value={"success": True, "result": "ok"})
    factory = make_factory("", tools={"some_tool": mock_tool})
    state = make_initial_state("do it")
    state["current_plan"] = [{"step": 1, "tool": "some_tool", "args": {}}]
    state["active_step_index"] = 0
    await factory.execute_node(state)
    # Working memory should have recorded the step
    recent = factory._working_memory.get_recent_steps()
    assert len(recent) == 1
    assert recent[0]["tool"] == "some_tool"
    assert recent[0]["success"] is True


# ── reflect_node tests ────────────────────────────────────────────

def test_reflect_success_advances_index():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}, {"step": 2}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": True, "tool": "t"}]
    state["failure_counter"] = 0
    route, updates = factory.reflect_node(state)
    assert route == "delegate"
    assert updates["active_step_index"] == 1

def test_reflect_plan_complete_routes_to_end():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": True, "tool": "t"}]
    state["failure_counter"] = 0
    route, updates = factory.reflect_node(state)
    assert route == "end"

def test_reflect_failure_increments_counter():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": False, "error": "oops", "tool": "t"}]
    state["failure_counter"] = 0
    route, updates = factory.reflect_node(state)
    assert route == "plan"
    assert updates["failure_counter"] == 1

def test_reflect_max_retries_triggers_lifeline():
    factory = make_factory("")
    state = make_initial_state("x")
    state["current_plan"] = [{"step": 1}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": False, "error": "oops", "tool": "t"}]
    state["failure_counter"] = CFG.max_retries  # already at limit
    route, updates = factory.reflect_node(state)
    assert route == "lifeline"
    assert updates["failure_counter"] > CFG.max_retries

def test_reflect_empty_history_safe():
    factory = make_factory("")
    state = make_initial_state("x")
    state["step_history"] = []
    route, updates = factory.reflect_node(state)
    assert route == "end"


from jaraxxus.memory.codex import CodexStore


def make_factory_with_codex(llm_response, codex, tools=None):
    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(return_value=AIMessage(content=llm_response))
    return NodeFactory(llm=mock_llm, tools=tools or {}, config=CFG, codex=codex)


@pytest.mark.asyncio
async def test_plan_node_queries_codex_when_provided(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    await codex.store_lesson(
        task_description="List files in /tmp",
        solution_summary="Used list_directory tool",
        tools_used=["list_directory"],
        step_count=1,
    )
    original_query = codex.query_similar
    call_log = []
    async def tracked_query(text, top_k=3):
        call_log.append(text)
        return await original_query(text, top_k=top_k)
    codex.query_similar = tracked_query

    factory = make_factory_with_codex('{"type": "direct", "content": "done"}', codex=codex)
    state = make_initial_state("show me what is in /tmp")
    factory.plan_node(state)
    assert len(call_log) == 1
    codex.close()


@pytest.mark.asyncio
async def test_plan_node_injects_lessons_into_context(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    await codex.store_lesson(
        task_description="Create a directory tree",
        solution_summary="Used create_directory then write_file in two steps",
        tools_used=["create_directory", "write_file"],
        step_count=2,
    )
    captured = []
    def capture_invoke(messages):
        captured.extend(messages)
        return AIMessage(content='{"type": "direct", "content": "ok"}')

    mock_llm = MagicMock()
    mock_llm.invoke = MagicMock(side_effect=capture_invoke)
    factory = NodeFactory(llm=mock_llm, tools={}, config=CFG, codex=codex)
    factory.plan_node(make_initial_state("make a directory structure"))
    all_content = " ".join(m.content for m in captured if hasattr(m, "content"))
    assert "Past experience" in all_content or "Create a directory" in all_content
    codex.close()


def test_plan_node_no_codex_unchanged_behaviour():
    factory = make_factory('{"type": "direct", "content": "fine"}')
    updates = factory.plan_node(make_initial_state("do something"))
    assert updates["current_plan"][0]["type"] == "direct"


@pytest.mark.asyncio
async def test_reflect_node_stores_lesson_on_success(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    factory = make_factory_with_codex('{"type": "direct", "content": "x"}', codex=codex)
    state = make_initial_state("run a task")
    state["current_plan"] = [{"step": 1, "tool": "some_tool"}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": True, "tool": "some_tool", "result": "ok", "error": ""}]
    state["failure_counter"] = 0
    route, _ = factory.reflect_node(state)
    assert route == "end"
    results = await codex.query_similar("run a task", top_k=1)
    assert len(results) == 1
    codex.close()


@pytest.mark.asyncio
async def test_reflect_node_no_store_on_failure(tmp_path):
    codex = CodexStore(path=str(tmp_path / "codex"))
    factory = make_factory_with_codex('{"type": "direct", "content": "x"}', codex=codex)
    state = make_initial_state("do a thing")
    state["current_plan"] = [{"step": 1, "tool": "bad_tool"}]
    state["active_step_index"] = 0
    state["step_history"] = [{"step": 1, "success": False, "tool": "bad_tool", "result": {}, "error": "fail"}]
    state["failure_counter"] = 0
    factory.reflect_node(state)
    results = await codex.query_similar("do a thing", top_k=1)
    assert len(results) == 0
    codex.close()


def test_plan_node_sets_intent_class():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from jaraxxus.memory.embedder import NPUEmbedder
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content='{"type": "direct", "content": "ok"}')
    factory = NodeFactory(
        llm=mock_llm, tools={}, config=Config(),
        codex=None, embedder=NPUEmbedder(onnx_path=None),
    )
    state = make_initial_state("Write a Python function to sort a list")
    result = factory.plan_node(state)
    assert "intent_class" in result
    from jaraxxus.memory.embedder import INTENT_CLASSES
    assert result["intent_class"] in INTENT_CLASSES


def test_reflect_node_routes_lifeline_when_retries_exhausted():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from unittest.mock import MagicMock
    cfg = Config()
    cfg.max_retries = 1
    factory = NodeFactory(llm=MagicMock(), tools={}, config=cfg)
    state = dict(make_initial_state("test"))
    state["failure_counter"] = 2
    state["step_history"] = [{"success": False, "error": "oops", "tool": "x",
                               "args": {}, "step": 1, "timestamp": "2026"}]
    state["active_step_index"] = 0
    route, _ = factory.reflect_node(state)
    assert route == "lifeline"


def test_reflect_node_routes_lifeline_on_watchdog_escalate():
    from jaraxxus.agent.nodes import NodeFactory
    from jaraxxus.agent.state import make_initial_state
    from jaraxxus.config import Config
    from jaraxxus.watchdog import watchdog_client
    from unittest.mock import MagicMock
    watchdog_client._alerts.clear()
    watchdog_client.add_alert({
        "alert": "THRASH", "confidence": 0.9,
        "recommendation": "ESCALATE_TO_REASONER",
    })
    cfg = Config()
    cfg.max_retries = 5
    factory = NodeFactory(llm=MagicMock(), tools={}, config=cfg)
    state = dict(make_initial_state("test"))
    state["failure_counter"] = 1
    state["step_history"] = [{"success": False, "error": "loop", "tool": "x",
                               "args": {}, "step": 1, "timestamp": "2026"}]
    state["active_step_index"] = 0
    route, _ = factory.reflect_node(state)
    watchdog_client._alerts.clear()
    assert route == "lifeline"

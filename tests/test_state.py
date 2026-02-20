from jaraxxus.agent.state import AgentState, make_initial_state

def test_initial_state_defaults():
    state = make_initial_state("Hello")
    assert state["failure_counter"] == 0
    assert state["current_plan"] == []
    assert state["step_history"] == []
    assert state["context_summary"] == ""
    assert state["active_step_index"] == 0
    assert len(state["task_id"]) == 36  # UUID format

def test_initial_state_has_user_message():
    state = make_initial_state("Do something")
    messages = state["messages"]
    assert len(messages) == 1
    assert messages[0].content == "Do something"

def test_initial_state_unique_task_ids():
    state1 = make_initial_state("a")
    state2 = make_initial_state("b")
    assert state1["task_id"] != state2["task_id"]

def test_initial_state_has_watchdog_alerts():
    state = make_initial_state("test")
    assert state["watchdog_alerts"] == []

def test_initial_state_lifeline_level_zero():
    state = make_initial_state("test")
    assert state["lifeline_level"] == 0

def test_initial_state_intent_class_empty():
    state = make_initial_state("test")
    assert state["intent_class"] == ""

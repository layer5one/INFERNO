import asyncio
from jaraxxus.agent.nodes import NodeFactory as AgentSystem
from jaraxxus.config import load_config
from jaraxxus.agent.state import make_initial_state

async def main():
    config = load_config("config.json")
    agent = AgentSystem(config=config, tools={}, llm=None, llm_generator=None)
    
    # We will spoof the state to simulate 4 consecutive failures
    state = make_initial_state("Mock task for escalation test")
    
    print("\n--- STRIKE 1 (Watchdog loop) ---")
    state["failure_counter"] = 0
    state["plan"] = [{"step": 1, "tool": "mock", "args": {}}]
    state["active_step_index"] = 0
    state["step_history"] = [{"tool": "mock", "success": False, "result": "Crash 1"}]
    
    next_node, updates = agent.reflect_node(state)
    print(f"Next Node: {next_node}")
    print(f"Updates: {updates}")
    
    print("\n--- STRIKE 2 (Watchdog loop) ---")
    state.update(updates)
    next_node, updates = agent.reflect_node(state)
    print(f"Next Node: {next_node}")
    print(f"Updates: {updates}")

    print("\n--- STRIKE 3 (Antigravity Lifeline) ---")
    state.update(updates)
    next_node, updates = agent.reflect_node(state)
    print(f"Next Node: {next_node}")
    print(f"Updates: {updates}")
    
    # Simulate lifeline node processing strike 3
    print("\n--- LIFELINE NODE (Antigravity Execution) ---")
    state.update(updates)
    try:
        ll_updates = await agent.lifeline_node(state)
        print(f"Lifeline Updates: {ll_updates}")
    except Exception as e:
        print(f"Lifeline node threw: {e}")

    print("\n--- STRIKE 4 (Narrator Claude Code Escalation) ---")
    state["failure_counter"] = 3
    state["tool_history"].append({"tool": "mock", "success": False, "result": "Crash 4"})
    next_node, updates = agent.reflect_node(state)
    print(f"Next Node: {next_node}")
    print(f"Updates: {updates}")

    print("\n--- LIFELINE NODE (Narrator Execution) ---")
    state.update(updates)
    try:
        ll_updates = await agent.lifeline_node(state)
        print(f"Lifeline Updates: {ll_updates}")
    except Exception as e:
        print(f"Lifeline node threw: {e}")

if __name__ == "__main__":
    asyncio.run(main())

from jaraxxus.identity import build_system_prompt

def test_system_prompt_contains_name():
    prompt = build_system_prompt("Jaraxxus")
    assert "Jaraxxus" in prompt

def test_system_prompt_contains_philosophy():
    prompt = build_system_prompt("Jaraxxus")
    assert "Fail, Reflect, Mutate, Retry" in prompt

def test_system_prompt_not_generic():
    prompt = build_system_prompt("Jaraxxus")
    assert "AI assistant" not in prompt
    assert "language model" not in prompt.lower()

def test_system_prompt_custom_name():
    prompt = build_system_prompt("TestAgent")
    assert "TestAgent" in prompt

def test_system_prompt_contains_planning_format():
    prompt = build_system_prompt("Jaraxxus")
    assert '"type"' in prompt
    assert '"plan"' in prompt or "plan" in prompt
    assert '"direct"' in prompt or "direct" in prompt

from jaraxxus.identity import build_coder_prompt, build_reasoner_prompt, build_watchdog_context

def test_coder_prompt_mentions_synthesis():
    p = build_coder_prompt()
    assert isinstance(p, str) and len(p) > 50
    assert "synthesis" in p.lower() or "code" in p.lower()

def test_coder_prompt_says_no_explanation():
    p = build_coder_prompt()
    assert "No explanation" in p or "no explanation" in p

def test_reasoner_prompt_enables_chain_of_thought():
    p = build_reasoner_prompt()
    assert isinstance(p, str)
    assert "think" in p.lower() or "reason" in p.lower() or "chain" in p.lower()

def test_watchdog_context_returns_string():
    ctx = build_watchdog_context()
    assert isinstance(ctx, str) and len(ctx) > 20
    assert "LOOP" in ctx or "loop" in ctx.lower()

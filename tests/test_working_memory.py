import pytest
from jaraxxus.memory.working import WorkingMemory

def test_add_step_and_retrieve():
    wm = WorkingMemory(max_steps=5)
    wm.add_step({"step": 1, "tool": "read_file", "success": True})
    assert len(wm.get_recent_steps()) == 1

def test_overflow_triggers_chapter():
    wm = WorkingMemory(max_steps=3)
    steps = [{"step": i, "tool": "read_file", "success": True} for i in range(4)]
    for s in steps:
        wm.add_step(s)
    recent = wm.get_recent_steps()
    # Exactly 3 carry-over steps retained
    assert len(recent) == 3
    # The carry-over are the LAST 3 steps (steps 1, 2, 3 — indices 1-3)
    assert recent[0]["step"] == 1
    assert recent[2]["step"] == 3
    # Chapter summary was created
    assert wm.get_chapter_summary() != ""

def test_chapter_summary_mentions_completed_steps():
    wm = WorkingMemory(max_steps=2)
    wm.add_step({"step": 1, "tool": "write_file", "success": True, "result": "ok"})
    wm.add_step({"step": 2, "tool": "run_code", "success": False, "result": "error"})
    wm.add_step({"step": 3, "tool": "run_code", "success": True, "result": "ok"})
    summary = wm.get_chapter_summary()
    assert "write_file" in summary or "run_code" in summary

def test_reset_clears_steps_not_summary():
    wm = WorkingMemory(max_steps=5)
    wm.add_step({"step": 1, "tool": "x", "success": True})
    wm.force_chapter()
    wm.reset_steps()
    assert len(wm.get_recent_steps()) == 0
    assert wm.get_chapter_summary() != ""

def test_empty_force_chapter_is_safe():
    wm = WorkingMemory(max_steps=5)
    wm.force_chapter()  # should not raise
    assert wm.get_chapter_summary() == ""

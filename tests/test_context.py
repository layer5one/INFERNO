"""Tests for context loading and identity injection."""
import pytest
import json
from jaraxxus.context import load_context, format_context_block


def test_load_context_from_file(tmp_path):
    ctx_file = tmp_path / "context.json"
    ctx_file.write_text(json.dumps({
        "environment": {"owner": "Taylor"},
        "entities": {"Riker": {"type": "cat"}},
    }))
    ctx = load_context(str(ctx_file))
    assert ctx["environment"]["owner"] == "Taylor"
    assert "Riker" in ctx["entities"]


def test_load_context_missing_file_returns_empty():
    ctx = load_context("/nonexistent/path.json")
    assert ctx == {}


def test_format_context_block():
    ctx = {
        "environment": {"owner": "Taylor", "location": "apartment", "rooms": ["living room"]},
        "entities": {"Riker": {"type": "cat", "notes": "hates robovac"}},
        "network": {"subnet": "192.168.1.0/24"},
    }
    block = format_context_block(ctx)
    assert "SITUATIONAL AWARENESS" in block
    assert "Taylor" in block
    assert "Riker" in block
    assert "192.168.1.0/24" in block


def test_format_context_block_empty():
    block = format_context_block({})
    assert block == ""


def test_format_context_block_with_devices():
    ctx = {
        "environment": {},
        "devices": {"roborock": {"type": "robot_vacuum", "ip": "192.168.1.50"}},
    }
    block = format_context_block(ctx)
    assert "roborock" in block
    assert "robot_vacuum" in block

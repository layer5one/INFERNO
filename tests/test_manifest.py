"""Tests for the tool manifest — persistent registry of all tools."""
import json
import pytest
from jaraxxus.forge.manifest import Manifest


def test_manifest_create_with_builtins(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    assert m.get("filesystem") is not None
    assert m.get("sandbox") is not None
    assert m.get("filesystem")["type"] == "builtin"


def test_manifest_add_forged_tool(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(
        name="test_tool", tool_type="forged",
        path="mcp_servers/test_tool/server.py",
        functions=["do_thing"],
        description="A test tool",
        source_docs=["github:example/repo"],
    )
    entry = m.get("test_tool")
    assert entry is not None
    assert entry["type"] == "forged"
    assert entry["functions"] == ["do_thing"]


def test_manifest_extend_tool(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    m.extend_tool("t", ["f2", "f3"])
    entry = m.get("t")
    assert entry["functions"] == ["f1", "f2", "f3"]


def test_manifest_remove_tool(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    m.remove_tool("t")
    assert m.get("t") is None


def test_manifest_save_and_load(tmp_path):
    path = tmp_path / "manifest.json"
    m = Manifest(path=path)
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    m.save()
    m2 = Manifest(path=path)
    assert m2.get("t") is not None


def test_manifest_get_builtin_only(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    builtins = m.get_builtin_only()
    assert "filesystem" in builtins
    assert "t" not in builtins


def test_manifest_all_tools(tmp_path):
    m = Manifest(path=tmp_path / "manifest.json")
    m.add_tool(name="t", tool_type="forged", path="p",
               functions=["f1"], description="d")
    all_tools = m.all_tools()
    assert "filesystem" in all_tools
    assert "t" in all_tools

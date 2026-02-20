"""Tests for ToolSpec dataclass and validation."""
import pytest
from jaraxxus.forge.spec import ToolSpec, FunctionSpec, validate_spec


def test_tool_spec_creation():
    spec = ToolSpec(
        name="network_scanner",
        description="Scan local network for devices",
        functions=[FunctionSpec(
            name="scan_network",
            description="ARP scan a subnet",
            args={"subnet": "str"},
            returns="list[dict]",
        )],
    )
    assert spec.name == "network_scanner"
    assert len(spec.functions) == 1


def test_validate_spec_passes_valid():
    spec = ToolSpec(
        name="test_tool",
        description="A test tool",
        functions=[FunctionSpec(
            name="do_thing",
            description="Does a thing",
            args={"input": "str"},
            returns="dict",
        )],
    )
    errors = validate_spec(spec)
    assert errors == []


def test_validate_spec_fails_empty_name():
    spec = ToolSpec(name="", description="x", functions=[])
    errors = validate_spec(spec)
    assert any("name" in e.lower() for e in errors)


def test_validate_spec_fails_no_functions():
    spec = ToolSpec(name="x", description="x", functions=[])
    errors = validate_spec(spec)
    assert any("function" in e.lower() for e in errors)


def test_validate_spec_fails_duplicate_function_names():
    spec = ToolSpec(
        name="x", description="x",
        functions=[
            FunctionSpec(name="dupe", description="a", args={}, returns="str"),
            FunctionSpec(name="dupe", description="b", args={}, returns="str"),
        ],
    )
    errors = validate_spec(spec)
    assert any("duplicate" in e.lower() for e in errors)


def test_tool_spec_to_dict():
    spec = ToolSpec(
        name="test", description="test",
        functions=[FunctionSpec(name="f", description="d", args={"x": "int"}, returns="str")],
        dependencies=["httpx"],
        test_inputs={"x": 1},
        constraints=["LAN only"],
    )
    d = spec.to_dict()
    assert d["name"] == "test"
    assert d["dependencies"] == ["httpx"]
    assert d["functions"][0]["name"] == "f"


def test_tool_spec_from_dict():
    d = {
        "name": "test", "description": "test",
        "functions": [{"name": "f", "description": "d", "args": {"x": "int"}, "returns": "str"}],
    }
    spec = ToolSpec.from_dict(d)
    assert spec.name == "test"
    assert spec.functions[0].name == "f"

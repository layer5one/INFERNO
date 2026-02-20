import pytest
from jaraxxus.tools.registry import CapabilityDescriptor, CapabilityRegistry


def _desc(name="tool", tags=None):
    return CapabilityDescriptor(
        name=name, description="Test tool",
        capability_tags=tags or ["test"], specialist_node="orchestrator",
    )


def test_register_and_get():
    reg = CapabilityRegistry()
    d = _desc("my_tool")
    reg.register(d)
    assert reg.get("my_tool") is d


def test_deregister():
    reg = CapabilityRegistry()
    reg.register(_desc("tool_a"))
    reg.deregister("tool_a")
    assert reg.get("tool_a") is None


def test_deregister_nonexistent_is_silent():
    reg = CapabilityRegistry()
    reg.deregister("nope")  # must not raise


def test_get_available_returns_all_when_no_tags():
    reg = CapabilityRegistry()
    reg.register(_desc("a", ["code"]))
    reg.register(_desc("b", ["search"]))
    assert len(reg.get_available()) == 2


def test_get_available_filters_by_tag():
    reg = CapabilityRegistry()
    reg.register(_desc("coder", ["code_generation", "python"]))
    reg.register(_desc("searcher", ["search"]))
    avail = reg.get_available(tags=["code_generation"])
    assert len(avail) == 1 and avail[0].name == "coder"


def test_get_available_skips_unavailable():
    reg = CapabilityRegistry()
    d = _desc("offline")
    reg.register(d)
    d.is_available = False
    assert reg.get_available() == []


def test_all_includes_unavailable():
    reg = CapabilityRegistry()
    d = _desc("tool")
    reg.register(d)
    d.is_available = False
    assert len(reg.all()) == 1


@pytest.mark.asyncio
async def test_health_check_all_updates_availability():
    reg = CapabilityRegistry()

    async def healthy(): return True
    async def sick(): return False

    reg.register(CapabilityDescriptor(
        name="alive", description="up", capability_tags=["x"],
        specialist_node="node_b", health_check=healthy,
    ))
    reg.register(CapabilityDescriptor(
        name="dead", description="down", capability_tags=["y"],
        specialist_node="node_b", health_check=sick,
    ))
    await reg.health_check_all()
    assert reg.get("alive").is_available is True
    assert reg.get("dead").is_available is False


@pytest.mark.asyncio
async def test_health_check_all_marks_unavailable_on_exception():
    reg = CapabilityRegistry()

    async def exploding():
        raise RuntimeError("network timeout")

    reg.register(CapabilityDescriptor(
        name="fragile", description="will fail", capability_tags=["z"],
        specialist_node="node_b", health_check=exploding, is_available=True,
    ))
    await reg.health_check_all()
    assert reg.get("fragile").is_available is False

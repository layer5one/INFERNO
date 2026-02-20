"""Dynamic Capability Registry — the evolutionary spine of Phase 3+."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Callable

_log = logging.getLogger(__name__)


@dataclass
class CapabilityDescriptor:
    name: str
    description: str
    capability_tags: list[str]
    specialist_node: str  # "node_b" | "orchestrator" | "reasoner" | "node_c"
    endpoint: str | None = None
    health_check: Callable | None = None
    is_available: bool = True
    metadata: dict = field(default_factory=dict)


class CapabilityRegistry:
    def __init__(self) -> None:
        self._caps: dict[str, CapabilityDescriptor] = {}

    def register(self, descriptor: CapabilityDescriptor) -> None:
        self._caps[descriptor.name] = descriptor
        _log.info("Capability registered: %s", descriptor.name)

    def deregister(self, name: str) -> None:
        self._caps.pop(name, None)

    def get(self, name: str) -> CapabilityDescriptor | None:
        return self._caps.get(name)

    def get_available(self, tags: list[str] | None = None) -> list[CapabilityDescriptor]:
        caps = [c for c in self._caps.values() if c.is_available]
        if tags:
            caps = [c for c in caps if any(t in c.capability_tags for t in tags)]
        return caps

    def all(self) -> list[CapabilityDescriptor]:
        return list(self._caps.values())

    async def health_check_all(self) -> None:
        for cap in self._caps.values():
            if cap.health_check is not None:
                try:
                    cap.is_available = await cap.health_check()
                except Exception as e:
                    _log.warning("Health check failed for %s: %s", cap.name, e)
                    cap.is_available = False

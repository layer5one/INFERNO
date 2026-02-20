"""Environment context loader — reads context.json for situational awareness."""
from __future__ import annotations
import json
import logging
from pathlib import Path

_log = logging.getLogger(__name__)


def load_context(path: str | Path = "context.json") -> dict:
    """Load context.json. Returns empty dict if missing or invalid."""
    path = Path(path)
    if not path.exists():
        _log.info("No context.json found — booting without situational awareness")
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        _log.warning("Failed to load context.json: %s", e)
        return {}


def format_context_block(ctx: dict) -> str:
    """Format context dict into a prompt block for the LLM."""
    if not ctx:
        return ""
    parts = ["SITUATIONAL AWARENESS:"]
    env = ctx.get("environment", {})
    if env:
        parts.append(f"Location: {env.get('location', 'unknown')}")
        if env.get("owner"):
            parts.append(f"Operator: {env['owner']}")
        if env.get("rooms"):
            parts.append(f"Rooms: {', '.join(env['rooms'])}")
    entities = ctx.get("entities", {})
    for name, info in entities.items():
        desc = f"{name}: {info.get('type', 'unknown')}"
        if info.get("notes"):
            desc += f" — {info['notes']}"
        parts.append(desc)
    net = ctx.get("network", {})
    if net.get("subnet"):
        parts.append(f"Local network: {net['subnet']}")
    nodes = net.get("nodes", {})
    for nid, ninfo in nodes.items():
        parts.append(f"  {ninfo.get('name', nid)}: {ninfo.get('ip', '?')} ({ninfo.get('role', '?')})")
    devices = ctx.get("devices", {})
    for dname, dinfo in devices.items():
        parts.append(f"Device: {dname} ({dinfo.get('type', '?')}) at {dinfo.get('ip', '?')}")
    return "\n".join(parts)

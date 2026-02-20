"""Manifest — persistent JSON registry of all tools (built-in + forged)."""
from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path

_log = logging.getLogger(__name__)

_BUILTINS = {
    "filesystem": {
        "type": "builtin",
        "path": "mcp_servers/filesystem/server.py",
        "functions": ["read_file", "write_file", "list_directory", "create_directory"],
    },
    "sandbox": {
        "type": "builtin",
        "path": "mcp_servers/sandbox/server.py",
        "functions": ["run_code"],
    },
}


class Manifest:
    def __init__(self, path: str | Path = "mcp_servers/manifest.json") -> None:
        self._path = Path(path)
        self._tools: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text())
                self._tools = data.get("tools", {})
            except (json.JSONDecodeError, KeyError) as e:
                _log.warning("Manifest load failed (%s), starting fresh", e)
                self._tools = {}
        for name, entry in _BUILTINS.items():
            if name not in self._tools:
                self._tools[name] = dict(entry)

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "last_updated": datetime.now().isoformat(),
            "tools": self._tools,
        }
        self._path.write_text(json.dumps(data, indent=2))

    def get(self, name: str) -> dict | None:
        return self._tools.get(name)

    def add_tool(
        self, name: str, tool_type: str, path: str,
        functions: list[str], description: str = "",
        source_docs: list[str] | None = None,
    ) -> None:
        now = datetime.now().isoformat()
        self._tools[name] = {
            "type": tool_type,
            "path": path,
            "functions": functions,
            "description": description,
            "created": now,
            "last_extended": now,
            "forge_count": 1,
            "source_docs": source_docs or [],
        }
        self.save()

    def extend_tool(self, name: str, new_functions: list[str]) -> None:
        entry = self._tools.get(name)
        if entry is None:
            return
        existing = entry.get("functions", [])
        entry["functions"] = existing + [f for f in new_functions if f not in existing]
        entry["last_extended"] = datetime.now().isoformat()
        entry["forge_count"] = entry.get("forge_count", 0) + 1
        self.save()

    def remove_tool(self, name: str) -> None:
        self._tools.pop(name, None)
        self.save()

    def get_builtin_only(self) -> dict[str, dict]:
        return {k: v for k, v in self._tools.items() if v.get("type") == "builtin"}

    def all_tools(self) -> dict[str, dict]:
        return dict(self._tools)

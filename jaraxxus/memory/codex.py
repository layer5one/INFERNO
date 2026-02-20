"""LanceDB-backed experiential memory (the Codex).

Each lesson encodes a completed task: what was asked, what worked,
which tools were used, and how many steps it took.

Schema:
    id               str        UUID v4
    task_description str        Original user request / task summary
    vector           float32[]  384-dim sentence embedding
    solution_summary str        What the agent did that worked
    tools_used       str        JSON-encoded list[str]
    step_count       int        Number of plan steps taken
    timestamp        float      epoch seconds

Storage: config.codex_dir  (default ~/.jaraxxus/codex/)
"""
from __future__ import annotations
import json
import time
import uuid
from pathlib import Path
from typing import Any

import lancedb
from jaraxxus.memory.embedder import NPUEmbedder

_EMBED_DIM = 384
_DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _make_row(
    task_description: str,
    solution_summary: str,
    tools_used: list[str],
    step_count: int,
    embedding: list[float],
) -> dict[str, Any]:
    return {
        "id": str(uuid.uuid4()),
        "task_description": task_description,
        "vector": embedding,
        "solution_summary": solution_summary,
        "tools_used": json.dumps(tools_used),
        "step_count": step_count,
        "timestamp": time.time(),
    }


class CodexStore:
    TABLE_NAME = "lessons"

    def __init__(
        self,
        path: str,
        model_name: str = _DEFAULT_MODEL,
        embedder: NPUEmbedder | None = None,
    ) -> None:
        self._path = path
        self._model_name = model_name
        self._embedder = embedder or NPUEmbedder(onnx_path=None, model_name=model_name)
        Path(path).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(path)
        self._table: Any | None = None
        self._ensure_table()

    def _ensure_table(self) -> None:
        if self.TABLE_NAME in self._db.list_tables().tables:
            self._table = self._db.open_table(self.TABLE_NAME)
        else:
            seed = _make_row("__seed__", "__seed__", [], 0, [0.0] * _EMBED_DIM)
            self._table = self._db.create_table(self.TABLE_NAME, data=[seed])
            self._table.delete("task_description = '__seed__'")

    async def store_lesson(
        self,
        task_description: str,
        solution_summary: str,
        tools_used: list[str],
        step_count: int,
    ) -> str:
        embedding = self._embedder.embed(task_description)
        row = _make_row(task_description, solution_summary, tools_used, step_count, embedding)
        self._table.add([row])
        return row["id"]

    async def query_similar(self, text: str, top_k: int = 3) -> list[dict]:
        try:
            count = self._table.count_rows()
        except Exception:
            return []
        if count == 0:
            return []
        query_vec = self._embedder.embed(text)
        results = self._table.search(query_vec).limit(min(top_k, count)).to_list()
        output = []
        for row in results:
            tools = row.get("tools_used", "[]")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except (json.JSONDecodeError, ValueError):
                    tools = []
            output.append({
                "id": row["id"],
                "task_description": row["task_description"],
                "solution_summary": row["solution_summary"],
                "tools_used": tools,
                "step_count": row["step_count"],
                "timestamp": row["timestamp"],
            })
        return output

    def close(self) -> None:
        self._table = None
        self._db = None

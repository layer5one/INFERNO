"""Alexandria — LanceDB-backed documentation cache.

Stores library/API documentation for the Forge pipeline's research phase.
Semantic search via NPUEmbedder. LRU pruning for bounded growth.
"""
from __future__ import annotations
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import lancedb
from jaraxxus.memory.embedder import NPUEmbedder

_log = logging.getLogger(__name__)
_EMBED_DIM = 384


class AlexandriaStore:
    TABLE_NAME = "docs"

    def __init__(
        self,
        path: str,
        embedder: NPUEmbedder | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._path = path
        self._embedder = embedder or NPUEmbedder(onnx_path=None, model_name=model_name)
        Path(path).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(path)
        self._table: Any | None = None
        self._ensure_table()

    def _ensure_table(self) -> None:
        if self.TABLE_NAME in self._db.list_tables().tables:
            self._table = self._db.open_table(self.TABLE_NAME)
        else:
            seed = self._make_row("__seed__", "", "", "", [0.0] * _EMBED_DIM)
            self._table = self._db.create_table(self.TABLE_NAME, data=[seed])
            self._table.delete("source = '__seed__'")

    @staticmethod
    def _make_row(source, version, topic, content, embedding) -> dict:
        return {
            "id": str(uuid.uuid4()),
            "source": source,
            "version": version,
            "topic": topic,
            "content": content[:4000],
            "vector": embedding,
            "last_accessed": time.time(),
            "times_used": 0,
        }

    async def store_doc(
        self, source: str, version: str, topic: str, content: str,
    ) -> str:
        embedding = self._embedder.embed(content[:1000])
        row = self._make_row(source, version, topic, content, embedding)
        row["times_used"] = 1
        self._table.add([row])
        return row["id"]

    async def get_by_source(self, source: str) -> str | None:
        """Fetch exact match content by URL source if it exists."""
        try:
            results = self._table.search().where(f"source = '{source}'").limit(1).to_list()
            if results:
                row = results[0]
                # Update metadata for cache hit tracking
                try:
                    self._table.update(
                        where=f"id = '{row['id']}'",
                        values={"last_accessed": time.time(), "times_used": row.get("times_used", 0) + 1},
                    )
                except Exception:
                    pass
                return row["content"]
        except Exception as e:
            _log.warning("Alexandria source lookup failed: %s", e)
        return None

    async def query(self, text: str, top_k: int = 3) -> list[dict]:
        try:
            count = self._table.count_rows()
        except Exception:
            return []
        if count == 0:
            return []
        query_vec = self._embedder.embed(text)
        results = self._table.search(query_vec).limit(min(top_k, count)).to_list()
        # Update access metadata
        for row in results:
            try:
                self._table.update(
                    where=f"id = '{row['id']}'",
                    values={"last_accessed": time.time(), "times_used": row.get("times_used", 0) + 1},
                )
            except Exception:
                pass
        return [
            {
                "id": row["id"],
                "source": row["source"],
                "version": row["version"],
                "topic": row["topic"],
                "content": row["content"],
                "times_used": row.get("times_used", 0) + 1,
                "last_accessed": row.get("last_accessed", 0),
            }
            for row in results
        ]

    async def prune(self, max_age_days: int = 30, min_uses: int = 2) -> int:
        cutoff = time.time() - (max_age_days * 86400)
        try:
            count_before = self._table.count_rows()
            self._table.delete(f"last_accessed < {cutoff} AND times_used < {min_uses}")
            count_after = self._table.count_rows()
            pruned = count_before - count_after
            if pruned > 0:
                _log.info("Alexandria pruned %d stale entries", pruned)
            return pruned
        except Exception as e:
            _log.warning("Alexandria prune failed: %s", e)
            return 0

    def close(self) -> None:
        self._table = None
        self._db = None

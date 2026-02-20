"""SQLite-backed persistent conversation history."""
from __future__ import annotations
import time
import aiosqlite


_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    role        TEXT    NOT NULL,
    content     TEXT    NOT NULL,
    timestamp   REAL    NOT NULL,
    session_id  TEXT    NOT NULL
)
"""
_INSERT = "INSERT INTO messages (role, content, timestamp, session_id) VALUES (?, ?, ?, ?)"
_SELECT = "SELECT id, role, content, timestamp, session_id FROM messages ORDER BY id ASC LIMIT ? OFFSET ?"


class HistoryStore:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self._db = await aiosqlite.connect(self._db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute(_CREATE_TABLE)
        await self._db.commit()

    async def append(self, role: str, content: str, session_id: str) -> None:
        assert self._db is not None, "Call init() before append()"
        await self._db.execute(_INSERT, (role, content, time.time(), session_id))
        await self._db.commit()

    async def get(self, limit: int = 50, offset: int = 0) -> list[dict]:
        assert self._db is not None, "Call init() before get()"
        async with self._db.execute(_SELECT, (limit, offset)) as cursor:
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

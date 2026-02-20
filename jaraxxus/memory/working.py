from __future__ import annotations
import threading
from datetime import datetime


class WorkingMemory:
    """Manages the agent's short-term step history with Chapter overflow."""

    def __init__(self, max_steps: int = 10) -> None:
        self._max_steps = max_steps
        self._steps: list[dict] = []
        self._chapter_summary: str = ""
        self._lock = threading.RLock()

    def add_step(self, step: dict) -> None:
        with self._lock:
            self._steps.append(step)
            if len(self._steps) > self._max_steps:
                carry_size = min(3, len(self._steps) - 1)  # ensure at least 1 step is summarized
                carry = self._steps[-carry_size:]        # save last N as fresh context
                self._steps = self._steps[:-carry_size]  # temporarily set to "old" steps only
                self.force_chapter()                     # summarize only the old steps
                self._steps = carry                      # restore fresh carry-over (NOT in any chapter)

    def force_chapter(self) -> None:
        """Compress current steps into a Chapter summary."""
        with self._lock:
            if not self._steps:
                return
            tools_used = [s.get("tool", "?") for s in self._steps]
            successes = sum(1 for s in self._steps if s.get("success"))
            failures = len(self._steps) - successes
            timestamp = datetime.now().strftime("%H:%M")
            chapter = (
                f"[Chapter @ {timestamp}] Completed {len(self._steps)} steps. "
                f"Tools: {', '.join(set(tools_used))}. "
                f"Successes: {successes}, Failures: {failures}."
            )
            if self._chapter_summary:
                self._chapter_summary += " | " + chapter
            else:
                self._chapter_summary = chapter

    def get_recent_steps(self) -> list[dict]:
        with self._lock:
            return list(self._steps)

    def get_chapter_summary(self) -> str:
        with self._lock:
            return self._chapter_summary

    def reset_steps(self) -> None:
        with self._lock:
            self._steps = []

"""Diary entry operations backed by SQLite."""

from typing import Any

from ..db import Database


class Diary:
    """Write and read reflection and artistic-statement entries."""

    def __init__(self, db: Database):
        self.db = db

    def add(self, kind: str, text: str) -> int:
        """Store a non-empty diary entry."""
        normalized = text.strip()
        if not normalized:
            raise ValueError("Diary text must not be empty")
        return self.db.add_diary_entry(kind, normalized)

    def recent(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return recent entries, rejecting invalid limits."""
        if limit < 1:
            raise ValueError("Diary limit must be at least 1")
        return self.db.last_diary_entries(limit)

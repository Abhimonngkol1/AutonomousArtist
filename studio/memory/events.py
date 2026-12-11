"""Read helpers for the append-only SQLite event log."""

from typing import Any

from ..db import Database


def recent_events(db: Database, limit: int = 10) -> list[dict[str, Any]]:
    """Return recent structured events."""
    if limit < 1:
        raise ValueError("Event limit must be at least 1")
    return db.last_events(limit)

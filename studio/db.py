"""SQLite persistence helpers."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Small SQLite wrapper for studio state and event history."""

    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        """Create a connection with named-column access."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        """Create all Phase 0 tables and indexes."""
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ticks (
                    id INTEGER PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    trigger TEXT NOT NULL,
                    chosen_action TEXT,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY,
                    tick_id INTEGER NOT NULL REFERENCES ticks(id),
                    ts TEXT NOT NULL,
                    action TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    cost REAL NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS events_tick_id_idx ON events(tick_id);
                CREATE TABLE IF NOT EXISTS diary (
                    id INTEGER PRIMARY KEY,
                    ts TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY,
                    provider TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    artist TEXT,
                    url TEXT,
                    license TEXT,
                    local_path TEXT,
                    fetched_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS sources_provider_source_idx
                    ON sources(provider, source_id);
                CREATE TABLE IF NOT EXISTS studies (
                    source_db_id INTEGER PRIMARY KEY REFERENCES sources(id),
                    notes_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artworks (
                    id INTEGER PRIMARY KEY,
                    parent_id INTEGER REFERENCES artworks(id),
                    path TEXT NOT NULL,
                    prompt TEXT,
                    params_json TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    critique_json TEXT
                );
                CREATE TABLE IF NOT EXISTS caps (
                    day TEXT NOT NULL,
                    action TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, action)
                );
                """
            )

    def initialize_state(self, starting_energy: float) -> None:
        """Insert initial state values without overwriting existing state."""
        initial = {
            "energy": str(starting_energy),
            "active_project_id": "",
            "mood": "curious",
        }
        with self.connect() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO state(key, value) VALUES (?, ?)",
                initial.items(),
            )

    def get_state(self) -> dict[str, str]:
        """Return persisted state as a dictionary."""
        with self.connect() as connection:
            rows = connection.execute("SELECT key, value FROM state").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_state(self, key: str, value: str) -> None:
        """Insert or update one state value."""
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO state(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def create_tick(self, trigger: str) -> int:
        """Create an in-progress tick and return its ID."""
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO ticks(started_at, trigger, status) VALUES (?, ?, ?)",
                (utc_now(), trigger, "running"),
            )
            return int(cursor.lastrowid)

    def finish_tick(self, tick_id: int, action: str, status: str) -> None:
        """Mark a tick complete."""
        with self.connect() as connection:
            connection.execute(
                "UPDATE ticks SET ended_at = ?, chosen_action = ?, status = ? WHERE id = ?",
                (utc_now(), action, status, tick_id),
            )

    def add_event(
        self,
        tick_id: int,
        action: str,
        params: dict[str, Any],
        result: dict[str, Any],
        status: str,
        error: str | None,
        cost: float,
    ) -> None:
        """Append one event to the event history."""
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO events(
                    tick_id, ts, action, params_json, result_json, status, error, cost
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tick_id,
                    utc_now(),
                    action,
                    json.dumps(params, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    status,
                    error,
                    cost,
                ),
            )

    def last_events(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent events in chronological order."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, tick_id, ts, action, params_json, result_json, status, error, cost
                FROM events ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                **dict(row),
                "params": json.loads(row["params_json"]),
                "result": json.loads(row["result_json"]),
            }
            for row in reversed(rows)
        ]

    def latest_statement(self) -> str:
        """Return the newest artistic statement, if one exists."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT text FROM diary WHERE kind = 'statement' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return row["text"] if row else ""

    def add_diary_entry(self, kind: str, text: str) -> int:
        """Append a diary or artistic-statement entry."""
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO diary(ts, kind, text) VALUES (?, ?, ?)",
                (utc_now(), kind, text),
            )
            return int(cursor.lastrowid)

    def last_diary_entries(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return recent diary entries in chronological order."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id, ts, kind, text FROM diary ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def add_memory(self, text: str, metadata: dict[str, Any] | None = None) -> int:
        """Append a searchable memory for the dependency-free backend."""
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO memories(text, metadata_json, created_at) VALUES (?, ?, ?)",
                (
                    text,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def all_memories(self) -> list[dict[str, Any]]:
        """Return memories in insertion order."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id, text, metadata_json, created_at FROM memories ORDER BY id"
            ).fetchall()
        return [
            {
                **dict(row),
                "metadata": json.loads(row["metadata_json"]),
            }
            for row in rows
        ]

    def add_source(
        self,
        provider: str,
        source_id: str,
        title: str,
        artist: str | None,
        url: str,
        license_name: str,
        local_path: str | None,
    ) -> tuple[int, bool]:
        """Store source provenance once and return its ID and insertion status."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id FROM sources WHERE provider = ? AND source_id = ?",
                (provider, source_id),
            ).fetchone()
            if row:
                return int(row["id"]), False
            cursor = connection.execute(
                """
                INSERT INTO sources(
                    provider, source_id, title, artist, url, license, local_path, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    provider,
                    source_id,
                    title,
                    artist,
                    url,
                    license_name,
                    local_path,
                    utc_now(),
                ),
            )
            return int(cursor.lastrowid), True

    def find_source_id(self, provider: str, source_id: str) -> int | None:
        """Return the local source ID when a provider record is already stored."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id FROM sources WHERE provider = ? AND source_id = ?",
                (provider, source_id),
            ).fetchone()
        return int(row["id"]) if row else None

    def get_source(self, source_db_id: int) -> dict[str, Any] | None:
        """Return source metadata by its local SQLite ID."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT id, provider, source_id, title, artist, url, license, local_path,
                       fetched_at
                FROM sources WHERE id = ?
                """,
                (source_db_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_sources(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent inspiration and research provenance records."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, provider, source_id, title, artist, url, license, local_path,
                       fetched_at
                FROM sources ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def unstudied_sources(self, limit: int = 100) -> list[dict[str, Any]]:
        """List locally saved image sources that have no study record."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT sources.id, sources.provider, sources.source_id, sources.title,
                       sources.artist, sources.url, sources.license, sources.local_path,
                       sources.fetched_at
                FROM sources
                LEFT JOIN studies ON studies.source_db_id = sources.id
                WHERE sources.local_path IS NOT NULL AND studies.source_db_id IS NULL
                ORDER BY sources.id LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_study(
        self,
        source_db_id: int,
        notes: dict[str, Any],
        embedding: list[float],
        embedding_model: str,
    ) -> None:
        """Store structured study notes and an image feature vector."""
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO studies(
                    source_db_id, notes_json, embedding_json, embedding_model, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    source_db_id,
                    json.dumps(notes, ensure_ascii=False),
                    json.dumps(embedding),
                    embedding_model,
                    utc_now(),
                ),
            )

    def get_study(self, source_db_id: int) -> dict[str, Any] | None:
        """Return persisted study notes and embedding."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT source_db_id, notes_json, embedding_json, embedding_model, created_at
                FROM studies WHERE source_db_id = ?
                """,
                (source_db_id,),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["notes"] = json.loads(result.pop("notes_json"))
        result["embedding"] = json.loads(result.pop("embedding_json"))
        return result

    def recent_studies(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return recent source studies with structured notes for prompt composition."""
        if limit < 1:
            raise ValueError("Study result limit must be at least 1.")
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT sources.id AS source_id, sources.title, studies.notes_json,
                       studies.created_at
                FROM studies
                JOIN sources ON sources.id = studies.source_db_id
                ORDER BY studies.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "source_id": int(row["source_id"]),
                "title": row["title"],
                "notes": json.loads(row["notes_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def add_artwork(
        self,
        parent_id: int | None,
        path: str,
        prompt: str,
        params: dict[str, Any],
        stage: str,
        status: str = "draft",
    ) -> int:
        """Persist a generated artwork and return its database ID."""
        if stage not in {"sketch", "developed", "final"}:
            raise ValueError("Artwork stage must be sketch, developed, or final.")
        if status not in {"draft", "published", "archived", "discarded", "pending"}:
            raise ValueError("Unsupported artwork status.")
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO artworks(
                    parent_id, path, prompt, params_json, stage, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parent_id,
                    path,
                    prompt,
                    json.dumps(params, ensure_ascii=False),
                    stage,
                    status,
                    utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def get_artwork(self, artwork_id: int) -> dict[str, Any] | None:
        """Return one artwork with decoded generation parameters and critique."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT id, parent_id, path, prompt, params_json, stage, status,
                       created_at, critique_json
                FROM artworks WHERE id = ?
                """,
                (artwork_id,),
            ).fetchone()
        if row is None:
            return None
        artwork = dict(row)
        artwork["params"] = json.loads(artwork.pop("params_json"))
        critique_json = artwork.pop("critique_json")
        artwork["critique"] = json.loads(critique_json) if critique_json else None
        return artwork

    def developable_artworks(self, limit: int = 20) -> list[dict[str, Any]]:
        """List draft sketches and developed works, newest first."""
        if limit < 1:
            raise ValueError("Artwork result limit must be at least 1.")
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, parent_id, path, prompt, params_json, stage, status, created_at
                FROM artworks
                WHERE status = 'draft' AND stage IN ('sketch', 'developed')
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        artworks = []
        for row in rows:
            artwork = dict(row)
            artwork["params"] = json.loads(artwork.pop("params_json"))
            artworks.append(artwork)
        return artworks

    def cap_count(self, day: str, action: str) -> int:
        """Get today's count for one action or LLM calls."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT count FROM caps WHERE day = ? AND action = ?",
                (day, action),
            ).fetchone()
        return int(row["count"]) if row else 0

    def increment_cap(self, day: str, action: str) -> None:
        """Increment today's count for one action or LLM calls."""
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO caps(day, action, count) VALUES (?, ?, 1)
                ON CONFLICT(day, action) DO UPDATE SET count = count + 1
                """,
                (day, action),
            )

    def recent_ticks(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent ticks in chronological order."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, started_at, ended_at, trigger, chosen_action, status
                FROM ticks ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def artwork_counts(self) -> dict[str, int]:
        """Count artworks grouped by status."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM artworks GROUP BY status"
            ).fetchall()
        return {row["status"]: int(row["count"]) for row in rows}

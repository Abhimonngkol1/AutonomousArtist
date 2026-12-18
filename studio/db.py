"""SQLite persistence helpers."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARTWORK_STATUSES = {"draft", "pending", "published", "archived", "discarded"}
ARTWORK_COLUMNS = (
    "id, parent_id, path, prompt, params_json, stage, status, created_at, "
    "critique_json, decision_json, publication_json, "
    "caretaker_rating, caretaker_comment, rated_at, series_id"
)
# Columns added after Phase 3; created on demand so older databases keep working.
REQUEST_STATUSES = ("open", "approved", "declined", "done")
MIGRATION_COLUMNS = {
    "artworks": {
        "decision_json": "TEXT",
        "publication_json": "TEXT",
        # Your opinion of a work: 1 liked, -1 disliked, NULL not rated.
        "caretaker_rating": "INTEGER",
        "caretaker_comment": "TEXT",
        "rated_at": "TEXT",
        "series_id": "INTEGER",
    },
    "sources": {"metadata_json": "TEXT"},
    "requests": {"kind": "TEXT NOT NULL DEFAULT 'ability'", "artwork_id": "INTEGER"},
    # art: books about making art; inspiration: poetry, nature writing, and the like.
    "books": {"kind": "TEXT NOT NULL DEFAULT 'art'"},
}
BOOK_KINDS = ("art", "inspiration")
# Series the artist may keep going at once; each gets its turn.
MAX_OPEN_SERIES = 3
SOURCE_COLUMNS = (
    "id, provider, source_id, title, artist, url, license, local_path, fetched_at, metadata_json"
)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Small SQLite wrapper for studio state and event history."""

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success or roll back on error, then close it.

        sqlite3's own ``with connection`` only commits; closing explicitly matters on
        Windows, where an open handle blocks deleting or replacing the database file.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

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
                CREATE TABLE IF NOT EXISTS artwork_embeddings (
                    artwork_id INTEGER PRIMARY KEY REFERENCES artworks(id),
                    embedding_json TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    ask TEXT NOT NULL,
                    why TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    times_felt INTEGER NOT NULL DEFAULT 1,
                    reply TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL DEFAULT 'ability',
                    artwork_id INTEGER
                );
                CREATE TABLE IF NOT EXISTS books (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    added_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    license TEXT NOT NULL DEFAULT '',
                    local_path TEXT NOT NULL UNIQUE,
                    sections INTEGER NOT NULL,
                    next_section INTEGER NOT NULL DEFAULT 0,
                    finished_at TEXT,
                    kind TEXT NOT NULL DEFAULT 'art'
                );
                CREATE TABLE IF NOT EXISTS series (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    theme TEXT NOT NULL,
                    goal TEXT NOT NULL DEFAULT '',
                    seed TEXT NOT NULL DEFAULT '',
                    planned_count INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    reflection TEXT NOT NULL DEFAULT '',
                    ended_at TEXT
                );
                CREATE TABLE IF NOT EXISTS caps (
                    day TEXT NOT NULL,
                    action TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, action)
                );
                """
            )
            for table, columns in MIGRATION_COLUMNS.items():
                existing = {
                    row["name"]
                    for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
                }
                for column, column_type in columns.items():
                    if column not in existing:
                        connection.execute(
                            f"ALTER TABLE {table} ADD COLUMN {column} {column_type}"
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
        metadata: dict[str, Any] | None = None,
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
                    provider, source_id, title, artist, url, license, local_path,
                    fetched_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    json.dumps(metadata or {}, ensure_ascii=False),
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

    @staticmethod
    def _decode_source(row: sqlite3.Row) -> dict[str, Any]:
        """Decode a sources row, exposing its metadata as a dict."""
        source = dict(row)
        raw = source.pop("metadata_json", None)
        source["metadata"] = json.loads(raw) if raw else {}
        return source

    def get_source(self, source_db_id: int) -> dict[str, Any] | None:
        """Return source metadata by its local SQLite ID."""
        with self.connect() as connection:
            row = connection.execute(
                f"SELECT {SOURCE_COLUMNS} FROM sources WHERE id = ?",
                (source_db_id,),
            ).fetchone()
        return self._decode_source(row) if row else None

    def list_sources(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent inspiration and research provenance records."""
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT {SOURCE_COLUMNS} FROM sources ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._decode_source(row) for row in reversed(rows)]

    # -- improvement requests (the artist's message board to you) ----------
    def add_request(
        self, ask: str, why: str, source: str, kind: str = "ability", artwork_id: int | None = None
    ) -> int:
        """Store a new request from the artist: an ability to add, or a question."""
        now = utc_now()
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO requests(created_at, updated_at, ask, why, source, kind, artwork_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (now, now, ask, why, source, kind, artwork_id),
            )
            return int(cursor.lastrowid)

    def felt_again(self, request_id: int, why: str) -> None:
        """The artist felt the same need again: count it and keep the newest reason."""
        with self.connect() as connection:
            connection.execute(
                "UPDATE requests SET times_felt = times_felt + 1, updated_at = ?, "
                "why = CASE WHEN ? != '' THEN ? ELSE why END WHERE id = ?",
                (utc_now(), why, why, request_id),
            )

    def list_requests(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """Requests, newest activity first, optionally of one status."""
        query = "SELECT * FROM requests"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        with self.connect() as connection:
            rows = connection.execute(
                query + " ORDER BY updated_at DESC, id DESC LIMIT ?", (*params, limit)
            ).fetchall()
        return [dict(row) for row in rows]

    # -- the library (books the artist reads, one section per visit) ---------
    def add_book(
        self,
        title: str,
        author: str,
        url: str,
        license_name: str,
        local_path: str,
        sections: int,
        kind: str = "art",
    ) -> tuple[int, bool]:
        """Store a book; returns (id, inserted). A book already in the library is kept."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id FROM books WHERE local_path = ?", (local_path,)
            ).fetchone()
            if row:
                return int(row["id"]), False
            cursor = connection.execute(
                "INSERT INTO books(added_at, title, author, url, license, local_path, sections, kind) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (utc_now(), title, author, url, license_name, local_path, sections,
                 kind if kind in BOOK_KINDS else "art"),
            )
            return int(cursor.lastrowid), True

    def list_books(self) -> list[dict[str, Any]]:
        """Every book in the library, in reading order."""
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM books ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def current_book(self, kind: str | None = None) -> dict[str, Any] | None:
        """The first book not yet finished (of one kind, if given)."""
        where, params = "next_section < sections", ()
        if kind is not None:
            where, params = where + " AND kind = ?", (kind,)
        with self.connect() as connection:
            row = connection.execute(
                f"SELECT * FROM books WHERE {where} ORDER BY id LIMIT 1", params
            ).fetchone()
        return dict(row) if row else None

    def start_series(self, theme: str, goal: str, planned_count: int, seed: str = "") -> int:
        """Open a new series of related works, alongside any already open."""
        if len(self.open_series()) >= MAX_OPEN_SERIES:
            raise ValueError(
                f"{MAX_OPEN_SERIES} series are already open; finish one before starting another."
            )
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO series(created_at, theme, goal, seed, planned_count) "
                "VALUES (?, ?, ?, ?, ?)",
                (utc_now(), theme, goal, seed, planned_count),
            )
            return int(cursor.lastrowid)

    def open_series(self) -> list[dict[str, Any]]:
        """The series the artist is working on, oldest first, with their work counts."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM series WHERE status = 'open' ORDER BY id"
            ).fetchall()
        return [self._with_work_count(dict(row)) for row in rows]

    def get_series(self, series_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM series WHERE id = ?", (series_id,)).fetchone()
        return self._with_work_count(dict(row)) if row else None

    def list_series(self, limit: int = 10) -> list[dict[str, Any]]:
        """Series, newest first."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM series ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._with_work_count(dict(row)) for row in rows]

    def _with_work_count(self, series: dict[str, Any]) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM artworks WHERE series_id = ? AND stage = 'sketch'",
                (series["id"],),
            ).fetchone()
        series["works"] = int(row["n"])
        return series

    def series_artworks(self, series_id: int) -> list[dict[str, Any]]:
        """The works of one series, oldest first."""
        return self._query_artworks_ordered("series_id = ?", (series_id,), "id ASC", 200)

    def count_artworks_since(self, timestamp: str) -> int:
        """New sketches made after a moment (UTC ISO timestamp)."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM artworks WHERE stage = 'sketch' AND created_at > ?",
                (timestamp,),
            ).fetchone()
        return int(row["n"])

    def last_free_sketch_id(self) -> int:
        """The newest sketch outside any series (0 if none)."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT MAX(id) AS n FROM artworks WHERE stage = 'sketch' AND series_id IS NULL"
            ).fetchone()
        return int(row["n"] or 0)

    def set_artwork_series(self, artwork_id: int, series_id: int | None) -> None:
        self._update_artwork(artwork_id, {"series_id": series_id})

    def end_series(self, series_id: int, status: str, reflection: str) -> None:
        """Close a series as finished (it reached its size) or abandoned."""
        if status not in ("finished", "abandoned"):
            raise ValueError("A series ends finished or abandoned.")
        with self.connect() as connection:
            connection.execute(
                "UPDATE series SET status = ?, reflection = ?, ended_at = ? "
                "WHERE id = ? AND status = 'open'",
                (status, reflection, utc_now(), series_id),
            )

    def finish_book(self, book_id: int) -> None:
        """Mark a book read to the end (e.g. when its text turned out shorter)."""
        with self.connect() as connection:
            connection.execute(
                "UPDATE books SET next_section = sections, finished_at = COALESCE(finished_at, ?) "
                "WHERE id = ?",
                (utc_now(), book_id),
            )

    def advance_book(self, book_id: int) -> None:
        """Mark one more section read; record when the book is finished."""
        with self.connect() as connection:
            connection.execute(
                "UPDATE books SET next_section = next_section + 1 WHERE id = ?", (book_id,)
            )
            connection.execute(
                "UPDATE books SET finished_at = ? "
                "WHERE id = ? AND next_section >= sections AND finished_at IS NULL",
                (utc_now(), book_id),
            )

    def get_request(self, request_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        return dict(row) if row else None

    def answer_request(self, request_id: int, status: str, reply: str = "") -> None:
        """Record your answer to a request: approved, declined, done, or open again."""
        if status not in REQUEST_STATUSES:
            raise ValueError(f"Request status must be one of {', '.join(REQUEST_STATUSES)}.")
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE requests SET status = ?, reply = ?, updated_at = ? WHERE id = ?",
                (status, reply.strip(), utc_now(), request_id),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"No request with ID {request_id}.")

    def past_research_queries(self, limit: int = 500) -> list[str]:
        """Topics the studio searched for in earlier research, newest first."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT params_json, result_json FROM events WHERE action = 'research' "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        queries: list[str] = []
        for row in rows:
            for raw, key in ((row["result_json"], "data"), (row["params_json"], None)):
                try:
                    record = json.loads(raw or "{}")
                except json.JSONDecodeError:
                    continue
                if key:
                    record = record.get(key) or {}
                    tried = record.get("topics_tried") if isinstance(record, dict) else None
                    if isinstance(tried, list):
                        queries.extend(t.strip() for t in tried if isinstance(t, str) and t.strip())
                query = record.get("query") if isinstance(record, dict) else None
                if isinstance(query, str) and query.strip():
                    queries.append(query.strip())
                    break
        return queries

    def fruitless_research_topics(self, limit: int = 500) -> list[str]:
        """Topics an earlier research visit tried and found nothing for, newest first."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT result_json FROM events WHERE action = 'research' AND status = 'skipped' "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        topics: list[str] = []
        for row in rows:
            try:
                data = json.loads(row["result_json"] or "{}").get("data") or {}
            except (json.JSONDecodeError, AttributeError):
                continue
            tried = data.get("topics_tried") if isinstance(data, dict) else None
            if isinstance(tried, list):
                topics.extend(t.strip() for t in tried if isinstance(t, str) and t.strip())
        return topics

    def research_sources(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return researched pages (Wikipedia and the web), newest first."""
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT {SOURCE_COLUMNS} FROM sources WHERE provider IN ('wikipedia', 'web') "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._decode_source(row) for row in rows]

    def unstudied_sources(self, limit: int = 100) -> list[dict[str, Any]]:
        """List locally saved image sources that have no study record."""
        columns = ", ".join(f"sources.{c.strip()}" for c in SOURCE_COLUMNS.split(","))
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {columns}
                FROM sources
                LEFT JOIN studies ON studies.source_db_id = sources.id
                WHERE sources.local_path IS NOT NULL AND studies.source_db_id IS NULL
                ORDER BY sources.id LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._decode_source(row) for row in rows]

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
        if status not in ARTWORK_STATUSES:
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

    @staticmethod
    def _decode_artwork(row: sqlite3.Row) -> dict[str, Any]:
        """Decode an artworks row's JSON columns into Python values."""
        artwork = dict(row)
        artwork["params"] = json.loads(artwork.pop("params_json"))
        for column, key in (
            ("critique_json", "critique"),
            ("decision_json", "decision"),
            ("publication_json", "publication"),
        ):
            raw = artwork.pop(column, None)
            artwork[key] = json.loads(raw) if raw else None
        return artwork

    def _query_artworks(self, where: str, params: tuple[Any, ...], limit: int) -> list[dict[str, Any]]:
        """Return decoded artworks matching a fixed WHERE clause, newest first."""
        return self._query_artworks_ordered(where, params, "id DESC", limit)

    def _query_artworks_ordered(
        self, where: str, params: tuple[Any, ...], order: str, limit: int
    ) -> list[dict[str, Any]]:
        """Decoded artworks matching a fixed WHERE clause in a fixed order."""
        if limit < 1:
            raise ValueError("Artwork result limit must be at least 1.")
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT {ARTWORK_COLUMNS} FROM artworks WHERE {where} "
                f"ORDER BY {order} LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [self._decode_artwork(row) for row in rows]

    def get_artwork(self, artwork_id: int) -> dict[str, Any] | None:
        """Return one artwork with decoded parameters, critique, and decision."""
        with self.connect() as connection:
            row = connection.execute(
                f"SELECT {ARTWORK_COLUMNS} FROM artworks WHERE id = ?",
                (artwork_id,),
            ).fetchone()
        return self._decode_artwork(row) if row else None

    def developable_artworks(self, limit: int = 20) -> list[dict[str, Any]]:
        """List undecided or revise-marked draft sketches and developed works."""
        return self._query_artworks(
            "status = 'draft' AND stage IN ('sketch', 'developed') AND ("
            "decision_json IS NULL "
            "OR json_extract(decision_json, '$.choice') = 'revise')",
            (),
            limit,
        )

    def uncritiqued_artworks(self, limit: int = 20) -> list[dict[str, Any]]:
        """List draft artworks that have not been critiqued yet."""
        return self._query_artworks(
            "status = 'draft' AND critique_json IS NULL",
            (),
            limit,
        )

    def undecided_artworks(self, limit: int = 20) -> list[dict[str, Any]]:
        """List critiqued draft artworks that have no decision yet."""
        return self._query_artworks(
            "status = 'draft' AND critique_json IS NOT NULL AND decision_json IS NULL",
            (),
            limit,
        )

    def publishable_artworks(self, limit: int = 20) -> list[dict[str, Any]]:
        """List draft artworks whose decision was to publish."""
        return self._query_artworks(
            "status = 'draft' AND json_extract(decision_json, '$.choice') = 'publish'",
            (),
            limit,
        )

    def published_artworks(self) -> list[dict[str, Any]]:
        """Return every published artwork, newest first."""
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT {ARTWORK_COLUMNS} FROM artworks "
                "WHERE status = 'published' ORDER BY id DESC"
            ).fetchall()
        return [self._decode_artwork(row) for row in rows]

    def action_counts_since(self, timestamp: str) -> dict[str, int]:
        """How often each action ran since a moment, most frequent first."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT action, COUNT(*) AS n FROM events WHERE ts >= ? "
                "GROUP BY action ORDER BY n DESC",
                (timestamp,),
            ).fetchall()
        return {row["action"]: int(row["n"]) for row in rows}

    def list_artworks(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent artworks in chronological order."""
        return list(reversed(self._query_artworks("1 = 1", (), limit)))

    def _update_artwork(self, artwork_id: int, assignments: dict[str, Any]) -> None:
        """Update fixed artwork columns, failing when the artwork does not exist."""
        allowed = {
            "status", "critique_json", "decision_json", "publication_json",
            "caretaker_rating", "caretaker_comment", "rated_at", "series_id",
        }
        if not assignments or not set(assignments) <= allowed:
            raise ValueError("Unsupported artwork update.")
        if "status" in assignments and assignments["status"] not in ARTWORK_STATUSES:
            raise ValueError("Unsupported artwork status.")
        columns = ", ".join(f"{column} = ?" for column in assignments)
        with self.connect() as connection:
            cursor = connection.execute(
                f"UPDATE artworks SET {columns} WHERE id = ?",
                (*assignments.values(), artwork_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Artwork {artwork_id} does not exist.")

    def rate_artwork(self, artwork_id: int, rating: int | None, comment: str = "") -> None:
        """Record your opinion of a work: 1 liked, -1 disliked, None to clear it."""
        if rating not in (1, -1, None):
            raise ValueError("A rating is 1 (liked), -1 (disliked), or None (cleared).")
        self._update_artwork(
            artwork_id,
            {
                "caretaker_rating": rating,
                "caretaker_comment": " ".join(comment.split())[:500] if rating else None,
                "rated_at": utc_now() if rating else None,
            },
        )

    def caretaker_ratings(self, limit: int = 8) -> list[dict[str, Any]]:
        """Works you rated, most recently rated first."""
        return self._query_artworks_ordered(
            "caretaker_rating IS NOT NULL", (), "rated_at DESC", limit
        )

    def set_critique(self, artwork_id: int, critique: dict[str, Any]) -> None:
        """Store a critique for one artwork."""
        self._update_artwork(
            artwork_id, {"critique_json": json.dumps(critique, ensure_ascii=False)}
        )

    def set_decision(
        self,
        artwork_id: int,
        decision: dict[str, Any],
        status: str | None = None,
    ) -> None:
        """Store a review decision and optionally change the artwork's status."""
        assignments: dict[str, Any] = {
            "decision_json": json.dumps(decision, ensure_ascii=False)
        }
        if status is not None:
            assignments["status"] = status
        self._update_artwork(artwork_id, assignments)

    def set_publication(
        self,
        artwork_id: int,
        publication: dict[str, Any],
        status: str,
    ) -> None:
        """Store title and artist's note and set published, pending, or archived."""
        if status not in {"published", "pending", "archived"}:
            raise ValueError("Publication status must be published, pending, or archived.")
        self._update_artwork(
            artwork_id,
            {
                "publication_json": json.dumps(publication, ensure_ascii=False),
                "status": status,
            },
        )

    def set_artwork_status(self, artwork_id: int, status: str) -> None:
        """Change one artwork's status."""
        self._update_artwork(artwork_id, {"status": status})

    def artwork_children(self, artwork_id: int) -> list[dict[str, Any]]:
        """Works developed directly from this one, oldest first."""
        return self._query_artworks_ordered("parent_id = ?", (artwork_id,), "id ASC", 50)

    def creation_event(self, artwork_id: int) -> dict[str, Any] | None:
        """The experiment or develop event that made an artwork, with its reasoning."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id, tick_id, ts, action, params_json, result_json, status, error, cost "
                "FROM events WHERE action IN ('experiment', 'develop') "
                "AND status = 'ok' AND json_extract(result_json, '$.data.artwork_id') = ? "
                "ORDER BY id LIMIT 1",
                (artwork_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            **dict(row),
            "params": json.loads(row["params_json"]),
            "result": json.loads(row["result_json"]),
        }

    def artwork_lineage(self, artwork_id: int, max_depth: int = 100) -> list[dict[str, Any]]:
        """Return ancestors of an artwork, nearest parent first, guarding against cycles."""
        lineage: list[dict[str, Any]] = []
        seen = {artwork_id}
        current = self.get_artwork(artwork_id)
        while current is not None and current["parent_id"] is not None:
            parent_id = int(current["parent_id"])
            if parent_id in seen or len(lineage) >= max_depth:
                break
            seen.add(parent_id)
            current = self.get_artwork(parent_id)
            if current is not None:
                lineage.append(current)
        return lineage

    def add_artwork_embedding(
        self,
        artwork_id: int,
        embedding: list[float],
        embedding_model: str,
    ) -> None:
        """Store or replace the image feature vector of one of the studio's works."""
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO artwork_embeddings(
                    artwork_id, embedding_json, embedding_model, created_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(artwork_id) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    embedding_model = excluded.embedding_model,
                    created_at = excluded.created_at
                """,
                (artwork_id, json.dumps(embedding), embedding_model, utc_now()),
            )

    def critiqued_without_embedding(self, embedding_model: str) -> list[dict[str, Any]]:
        """Critiqued artworks that have no vector from this embedding model yet."""
        return self._query_artworks(
            "critique_json IS NOT NULL AND id NOT IN "
            "(SELECT artwork_id FROM artwork_embeddings WHERE embedding_model = ?)",
            (embedding_model,),
            1000,
        )

    def artwork_embeddings(
        self,
        embedding_model: str,
        exclude_id: int | None = None,
    ) -> list[tuple[int, list[float]]]:
        """Return stored own-work vectors made with the same embedding model."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT artwork_id, embedding_json FROM artwork_embeddings
                WHERE embedding_model = ? AND artwork_id != ?
                ORDER BY artwork_id
                """,
                (embedding_model, -1 if exclude_id is None else exclude_id),
            ).fetchall()
        return [
            (int(row["artwork_id"]), json.loads(row["embedding_json"]))
            for row in rows
        ]

    def delete_state(self, key: str) -> None:
        """Remove one state value if present."""
        with self.connect() as connection:
            connection.execute("DELETE FROM state WHERE key = ?", (key,))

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

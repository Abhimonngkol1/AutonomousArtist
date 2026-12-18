"""Series: a few related works around one theme, which come and go.

The artist starts a series when something it has been learning about catches on
(a research topic, the book it is reading, what its caretaker liked), makes
3-6 works around that theme, then ends it with a look back at what changed.
Several series can be open at once (up to MAX_OPEN_SERIES): new sketches take
turns between them and free sketches of the artist's own, so no series has to
be dropped to start another. A series ends once it has all its works.
"""

from typing import Any

from .caretaker import caretaker_taste
from .db import Database
from .library import reading_status

MIN_SERIES_SIZE = 3
MAX_SERIES_SIZE = 6
# Free sketches to make after a series ends before another one may start
# (only while no series is open).
WORKS_BETWEEN_SERIES = 2
LESSON_PREFIX = "From "


def _progress(db: Database, series: dict[str, Any]) -> dict[str, Any]:
    # Each new sketch is a part; revisions of a part belong to the series too,
    # but do not count as new parts.
    works = [w for w in db.series_artworks(int(series["id"])) if w["stage"] == "sketch"]
    return {
        "id": series["id"],
        "theme": series["theme"],
        "goal": series["goal"],
        "works_made": len(works),
        "planned": series["planned_count"],
        "complete": len(works) >= series["planned_count"],
        "last_part_id": max((int(w["id"]) for w in works), default=0),
        "works_so_far": [
            {
                "title": (work["params"].get("plan") or {}).get("title"),
                "composition": str((work["params"].get("plan") or {}).get("composition") or "")[:160],
            }
            for work in works[-4:]
        ],
    }


def open_series_progress(db: Database) -> list[dict[str, Any]]:
    """Every open series, oldest first, for prompts and the control panel."""
    return [_progress(db, series) for series in db.open_series()]


def series_progress(db: Database, series_id: int | None) -> dict[str, Any] | None:
    """One series, if it is still open."""
    if series_id is None:
        return None
    series = db.get_series(int(series_id))
    if series is None or series["status"] != "open":
        return None
    return _progress(db, series)


def next_series_turn(db: Database, allow_free: bool = True) -> dict[str, Any] | None:
    """The open series whose turn it is for the next sketch (None: a free sketch).

    Unfinished series and free sketches take turns: whichever was worked on
    longest ago goes next, so every open series keeps moving. A new series
    gets its first part straight away.
    """
    waiting = [p for p in open_series_progress(db) if not p["complete"]]
    if not waiting:
        return None
    turn = min(waiting, key=lambda p: (p["last_part_id"], p["id"]))
    if allow_free and db.last_free_sketch_id() < turn["last_part_id"]:
        return None
    return turn


def series_challenge(progress: dict[str, Any]) -> str:
    """The creative challenge for the next sketch of a series."""
    part = progress["works_made"] + 1
    return (
        f"Part {part} of {progress['planned']} of your series '{progress['theme']}': "
        f"{progress['goal'].rstrip('. ')}. Keep the series' theme, but take a new approach to it "
        "rather than repeating an earlier part."
    )


def works_since_last_series(db: Database) -> int | None:
    """Sketches made since the last series ended (None if none ever ended)."""
    ended = [s for s in db.list_series(limit=5) if s["status"] != "open" and s["ended_at"]]
    if not ended:
        return None
    return db.count_artworks_since(ended[0]["ended_at"])


def series_ideas(db: Database) -> dict[str, Any]:
    """What the artist has been taking in lately, to seed a theme."""
    # Imported here: importing the actions package from this module at load time
    # would be circular (the series actions import this module).
    from .actions.research import fresh_topics

    lessons = [
        memory["text"][:300]
        for memory in db.all_memories()[-80:]
        if memory["text"].startswith(LESSON_PREFIX)
    ][-3:]
    return {
        "topics_i_researched": [s["title"] for s in db.research_sources(limit=6)],
        "topics_i_want_to_explore": fresh_topics(db, limit=4),
        "book_i_am_reading": reading_status(db),
        "lessons_from_my_reading": lessons,
        "my_caretakers_taste": caretaker_taste(db, limit=4),
        "my_earlier_series": [
            {"theme": s["theme"], "how_it_ended": s["status"]} for s in db.list_series(limit=6)
        ],
        "my_open_series": [s["theme"] for s in db.open_series()],
    }

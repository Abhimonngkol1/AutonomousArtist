"""Is the artist improving? Numbers for the control panel's Progress tab."""

from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Any

from .actions import get_actions
from .db import Database
from .layouts import LAYOUTS

WINDOW = 10  # works compared in "recent vs before"
ACTION_DAYS = 14


def _average(values: list[float]) -> float | None:
    return round(mean(values), 2) if values else None


def progress_report(db: Database, limit: int = 400) -> dict[str, Any]:
    """Critique scores, novelty, intent, ratings, actions, series, and layouts over time."""
    works = []
    for artwork in db.list_artworks(limit=limit):  # oldest first
        critique = artwork.get("critique") or {}
        plan = artwork["params"].get("plan") or {}
        works.append(
            {
                "id": artwork["id"],
                "created_at": artwork["created_at"],
                "stage": artwork["stage"],
                "title": plan.get("title") or f"Artwork {artwork['id']}",
                "overall": critique.get("overall"),
                "novelty": critique.get("novelty"),
                "matches_intent": critique.get("matches_intent"),
                "rating": artwork.get("caretaker_rating"),
                "layout": artwork["params"].get("layout"),
                "series_id": artwork.get("series_id"),
            }
        )
    scored = [w["overall"] for w in works if w["overall"] is not None]
    recent, before = scored[-WINDOW:], scored[-2 * WINDOW:-WINDOW]
    judged = [w["matches_intent"] for w in works if w["matches_intent"]][-2 * WINDOW:]

    since = (datetime.now(timezone.utc) - timedelta(days=ACTION_DAYS)).isoformat()
    # Only what the artist chose: not automatic consolidation or the caretaker's reviews.
    chosen = set(get_actions())
    actions = {name: n for name, n in db.action_counts_since(since).items() if name in chosen}

    series = []
    for item in reversed(db.list_series(limit=20)):
        members = [w for w in works if w["series_id"] == item["id"] and w["overall"] is not None]
        series.append(
            {
                "theme": item["theme"],
                "status": item["status"],
                "works": item["works"],
                "planned": item["planned_count"],
                "first_score": members[0]["overall"] if members else None,
                "last_score": members[-1]["overall"] if len(members) > 1 else None,
            }
        )

    layouts = []
    for name in LAYOUTS:
        members = [w for w in works if w["layout"] == name]
        if not members:
            continue
        layouts.append(
            {
                "name": name,
                "works": len(members),
                "average_score": _average([w["overall"] for w in members if w["overall"] is not None]),
                "liked": sum(1 for w in members if w["rating"] == 1),
                "disliked": sum(1 for w in members if w["rating"] == -1),
            }
        )

    return {
        "works": works,
        "summary": {
            "works_made": len(works),
            "critiqued": len(scored),
            "recent_score": _average(recent),
            "earlier_score": _average(before),
            "window": WINDOW,
            "intent_judged": len(judged),
            "intent_yes": judged.count("yes"),
            "intent_partly": judged.count("partly"),
            "intent_no": judged.count("no"),
            "liked": sum(1 for w in works if w["rating"] == 1),
            "disliked": sum(1 for w in works if w["rating"] == -1),
        },
        "actions": {"days": ACTION_DAYS, "counts": actions},
        "series": series,
        "layouts": layouts,
    }

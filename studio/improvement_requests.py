"""The artist's message board: requests to you for new abilities.

The artist cannot change its own tools. When a reflection or a piece of
research shows it wants to do something its tools cannot do, it may ask you for
one specific improvement. Requests are not an action it can pick when bored:
they only come out of reflection and research, the same need is counted rather
than asked again, and declined or granted requests are not repeated. You answer
in the control panel (Requests tab); the artist sees your answers when it next
reflects.
"""

from typing import Any

from .db import Database
from .textsim import similarity, stem_similarity

# What the artist can actually do, so it can tell when something is beyond it.
MY_ABILITIES = (
    "I draw by listing flat-colour shapes (lines, rectangles, ellipses, polygons) on a "
    "512x512 canvas, with no brushes, gradients, textures, transparency, or photos. "
    "I can browse open-access museum collections (Met, Cleveland), look at an image "
    "with a small vision model, read Wikipedia summaries, read art books from my "
    "library, and critique my own work."
)
REQUEST_FIELDS_HELP = (
    "request_ask: only if this showed you need something your abilities cannot do, one "
    "specific improvement to ask your caretaker for (e.g. a new tool or source); "
    "otherwise leave it empty. request_why: what you wanted to do that you could not."
)
# Requests this alike are treated as the same need.
SAME_NEED = 0.45
MAX_ASK_CHARS = 300
MAX_WHY_CHARS = 600


def _same_need(first: str, second: str) -> bool:
    return max(similarity(first, second), stem_similarity(first, second)) >= SAME_NEED


def file_request(db: Database, ask: str | None, why: str | None, source: str) -> dict[str, Any] | None:
    """Record a request, merging it with the same earlier need. Returns what happened."""
    ask = " ".join((ask or "").split())[:MAX_ASK_CHARS]
    why = " ".join((why or "").split())[:MAX_WHY_CHARS]
    if len(ask) < 8:
        return None
    for existing in db.list_requests(limit=500):
        if not _same_need(ask, existing["ask"]):
            continue
        if existing["status"] == "open":
            db.felt_again(int(existing["id"]), why)
            return {"request_id": existing["id"], "result": "felt again"}
        # Already answered (approved, declined, or done): do not ask again.
        return {"request_id": existing["id"], "result": f"already {existing['status']}"}
    request_id = db.add_request(ask, why, source)
    return {"request_id": request_id, "result": "new request"}


def requests_for_prompt(db: Database, limit: int = 10) -> list[dict[str, Any]]:
    """The artist's own requests and your answers, for its prompts."""
    return [
        {
            "ask": request["ask"],
            "status": request["status"],
            "your_caretakers_reply": request["reply"] or None,
            "times_felt": request["times_felt"],
        }
        for request in db.list_requests(limit=limit)
    ]

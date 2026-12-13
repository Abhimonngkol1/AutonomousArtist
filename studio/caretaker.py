"""Your opinion of the artist's work, as the artist sees it.

You can rate any artwork in the control panel (liked or disliked, with an
optional comment). The artist sees your recent ratings when it plans a new
picture and when it reflects, so it can learn what you respond to without
being told what to make.
"""

from typing import Any

from .db import Database
from .safety import quote_untrusted_text


def caretaker_taste(db: Database, limit: int = 6) -> list[dict[str, Any]]:
    """Your most recent ratings, for the artist's prompts."""
    taste = []
    for artwork in db.caretaker_ratings(limit=limit):
        plan = artwork["params"].get("plan") or {}
        comment = artwork.get("caretaker_comment") or ""
        taste.append(
            {
                "artwork_id": artwork["id"],
                "title": plan.get("title"),
                "my_caretaker": "liked it" if artwork["caretaker_rating"] > 0 else "did not like it",
                "their_comment": quote_untrusted_text(comment, max_length=500) if comment else None,
                "what_it_was": str(plan.get("composition") or "")[:200],
            }
        )
    return taste

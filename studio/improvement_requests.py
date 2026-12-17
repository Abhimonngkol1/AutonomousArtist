"""The artist's message board: things only you, its caretaker, can give or answer.

There are two kinds of message:

- an **ability** request: something you could add, such as gradients, curves,
  a better model, or more books on a subject. The artist does not write these
  freely (a small model then writes advice to itself: "improve your
  composition..."). It picks what is missing from a fixed menu of things you
  could actually provide and says what it was trying to do. Feeling the same
  gap again adds to its count, so the board shows which gaps matter most.
- an **opinion** request: a question for you, optionally about one of its
  artworks. Your reply reaches the artist when it next reflects.

A third kind, **system**, is not from the artist: the watchdog (Claude Code,
checking the studio's errors and skips) files it when something needs you to
fix the machine or the setup. The artist never sees these.

Requests are not an action it can pick when bored: they come only out of
reflection, research, and reading. Answered requests are not asked again.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .db import Database
from .textsim import similarity, stem_similarity

# What the artist can actually do, so it can tell when something is beyond it.
MY_ABILITIES = (
    "I paint by listing shapes on a 512x512 canvas: lines, rectangles, ellipses, "
    "polygons, smooth curves and blobs, tapered brush strokes, linear gradients and "
    "radial glows, each with optional transparency, blur, and a texture inside it "
    "(grain, hatching, crosshatch, stipple), on a paper or canvas surface; I have no "
    "photos or per-pixel painting. "
    "I can browse open-access museum collections (Met, Cleveland), look at an image "
    "with a small vision model, read Wikipedia summaries, read art books from my "
    "library, and critique my own work."
)

# What the caretaker could add, as the artist would ask for it.
MISSING_ABILITIES: dict[str, str] = {
    "textures": "Let me paint with textures (paper, canvas, noise, hatching)",
    "pixel_painting": "Let me render my sketches in detail, pixel by pixel",
    "bigger_canvas": "Give me a bigger or differently shaped canvas",
    "better_eyes": "Give me a better vision model to look at images",
    "better_mind": "Give me a better language model to think with",
    "more_books": "Add more books to my library",
    "more_images": "Give me more images to study",
    "web_search": "Let me search the web beyond Wikipedia",
}
MissingAbility = Literal[
    "none",
    "textures",
    "pixel_painting",
    "bigger_canvas",
    "better_eyes",
    "better_mind",
    "more_books",
    "more_images",
    "web_search",
]
MISSING_HELP = (
    "missing_ability: 'none' unless something you wanted to do was impossible with "
    "my_abilities; then pick the one thing your caretaker could add: "
    + "; ".join(f"{key} = {label.lower()}" for key, label in MISSING_ABILITIES.items())
    + ". missing_detail: what you were trying to do (for more_books or more_images, the "
    "subject). Never use these fields for advice to yourself."
)

# Requests this alike are treated as the same need.
SAME_NEED = 0.45
MAX_ASK_CHARS = 300
MAX_WHY_CHARS = 600
# A request is for the caretaker. Text that reads as advice to the artist itself
# ("improve your composition", "practise notan") is not a request.
SELF_ADVICE_STARTS = (
    "improve", "practice", "practise", "focus", "experiment", "try", "use ", "create",
    "develop", "study", "learn", "explore", "refine", "enhance", "work on", "keep",
    "continue", "make", "draw", "apply", "analy", "critique", "i need to", "i will",
    "i should", "i would like to improve", "i want to improve", "what improvement",
)
SELF_ADVICE_PHRASES = ("your ability", "my ability to", "your understanding", "your skill")


class CaretakerMessage(BaseModel):
    """Fields an artist's reply may use to reach its caretaker."""

    model_config = ConfigDict(extra="ignore")

    missing_ability: MissingAbility = Field(
        default="none",
        description="'none', or the one thing your caretaker could add (see instructions)",
    )
    missing_detail: str = Field(
        default="",
        max_length=200,
        description="what you were trying to do that you could not",
    )


def schema_requiring(model: type[BaseModel], *names: str) -> dict[str, Any]:
    """The model's JSON schema with these fields required.

    A small model leaves optional fields out of its reply altogether, so it never
    asks for anything. Required fields with an explicit "none" or empty answer
    make it decide each time.
    """
    schema = model.model_json_schema()
    schema["required"] = list(dict.fromkeys([*schema.get("required", []), *names]))
    return schema


def looks_like_self_advice(text: str) -> bool:
    """True for text that tells the artist what to do rather than asking the caretaker."""
    lowered = " ".join(text.casefold().split())
    return lowered.startswith(SELF_ADVICE_STARTS) or any(
        phrase in lowered for phrase in SELF_ADVICE_PHRASES
    )


def _same_need(first: str, second: str) -> bool:
    return max(similarity(first, second), stem_similarity(first, second)) >= SAME_NEED


def _file(
    db: Database, ask: str, why: str, source: str, kind: str, artwork_id: int | None = None,
    exact: bool = False,
) -> dict[str, Any]:
    for existing in db.list_requests(limit=500):
        if existing.get("kind", "ability") != kind:
            continue
        same = existing["ask"] == ask if exact else _same_need(ask, existing["ask"])
        if not same or existing.get("artwork_id") != artwork_id:
            continue
        if existing["status"] == "open":
            db.felt_again(int(existing["id"]), why)
            return {"request_id": existing["id"], "result": "felt again"}
        # Already answered (approved, declined, or done): do not ask again.
        return {"request_id": existing["id"], "result": f"already {existing['status']}"}
    request_id = db.add_request(ask, why, source, kind=kind, artwork_id=artwork_id)
    return {"request_id": request_id, "result": "new request"}


def request_ability(
    db: Database, missing: str | None, detail: str | None, context: str, source: str
) -> dict[str, Any] | None:
    """Ask for something from the menu of abilities the caretaker could add."""
    if not missing or missing == "none" or missing not in MISSING_ABILITIES:
        return None
    detail = " ".join((detail or "").split())[:200]
    ask = MISSING_ABILITIES[missing]
    if missing in ("more_books", "more_images") and detail:
        ask = f"{ask} about {detail[:80]}"
    why = f"{context}: {detail}" if detail else context
    return _file(db, ask, why[:MAX_WHY_CHARS], source, "ability", exact=True)


def request_other(
    db: Database, ask: str | None, why: str | None, source: str
) -> dict[str, Any] | None:
    """A free-text ability request, kept only if it is really for the caretaker."""
    ask = " ".join((ask or "").split())[:MAX_ASK_CHARS]
    if len(ask) < 8 or looks_like_self_advice(ask):
        return None
    why = " ".join((why or "").split())[:MAX_WHY_CHARS]
    return _file(db, ask, why, source, "ability")


def request_system_fix(db: Database, ask: str, why: str, source: str = "watchdog") -> dict[str, Any]:
    """A fix only you can make to the system, filed by the watchdog, not the artist."""
    ask = " ".join(ask.split())[:MAX_ASK_CHARS]
    if not ask:
        raise ValueError("A system request needs an ask.")
    return _file(db, ask, " ".join(why.split())[:MAX_WHY_CHARS], source, "system")


def _artwork_named_in(db: Database, text: str) -> int | None:
    """The recent artwork whose title appears in the text (longest title wins)."""
    lowered = text.casefold()
    best: tuple[int, int] | None = None
    for artwork in db.list_artworks(limit=30):
        title = str((artwork["params"].get("plan") or {}).get("title") or "").strip()
        if len(title) >= 4 and title.casefold() in lowered:
            if best is None or len(title) > best[0]:
                best = (len(title), int(artwork["id"]))
    return best[1] if best else None


def ask_opinion(
    db: Database, question: str | None, artwork_id: int | None, source: str
) -> dict[str, Any] | None:
    """Ask the caretaker a question, optionally about one artwork."""
    question = " ".join((question or "").split())[:MAX_ASK_CHARS]
    if len(question) < 8 or "?" not in question or looks_like_self_advice(question):
        return None
    if artwork_id is not None and db.get_artwork(int(artwork_id)) is None:
        artwork_id = None
    if artwork_id is None:  # the model often names the work but leaves out its ID
        artwork_id = _artwork_named_in(db, question)
    # One open question at a time: wait for an answer before asking another.
    waiting = [
        request for request in db.list_requests("open")
        if request.get("kind") == "opinion"
        and not (_same_need(question, request["ask"]) and request.get("artwork_id") == artwork_id)
    ]
    if waiting:
        return {"request_id": waiting[0]["id"], "result": "still waiting for an answer"}
    return _file(db, question, "", source, "opinion", artwork_id=artwork_id)


def requests_for_prompt(db: Database, limit: int = 10) -> list[dict[str, Any]]:
    """The artist's own requests and your answers, for its prompts (no system fixes)."""
    own = [r for r in db.list_requests(limit=limit * 5) if r.get("kind") != "system"]
    return [
        {
            "kind": request.get("kind", "ability"),
            "ask": request["ask"],
            "about_artwork_id": request.get("artwork_id"),
            "status": request["status"],
            "your_caretakers_reply": request["reply"] or None,
            "times_felt": request["times_felt"],
        }
        for request in own[:limit]
    ]

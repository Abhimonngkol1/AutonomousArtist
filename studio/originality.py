"""Keeping new work original: novelty checks, creative challenges, own titles.

A small model left to itself keeps drawing the same picture with the same title.
Three things push against that:

- every new sketch gets a creative challenge (a constraint on palette,
  composition, or shapes), chosen at random and not repeated soon;
- before a sketch is saved it is rendered and compared with the studio's past
  work; if it is too close to one of them, the model is told which one and why,
  and asked again;
- each sketch is given a canvas colour far from recent works' backgrounds;
- a sketch may not reuse one of the studio's own recent titles.
"""

import json
import math
import random
import tempfile
from pathlib import Path
from typing import Any

from .backends.imagegen import ArtworkPlan

# A new sketch must differ at least this much from every past work (0-1).
MIN_SKETCH_NOVELTY = 0.3
# On the last try a sketch only has to be this new: losing the whole work over a
# picture slightly too close (novelty 0.20-0.28 in the live loop) cost more than it
# saved. A near-copy is still refused, and critique still scores novelty.
MIN_LAST_TRY_NOVELTY = 0.2
# Uncritiqued drafts are compared too (critiqued works keep a stored fingerprint).
RECENT_DRAFTS_COMPARED = 5
# The gate asks "is this different from what I have been making lately?". Comparing
# with every work ever made would get harder each day until nothing could pass;
# critique still scores novelty against the whole archive.
RECENT_WORKS_COMPARED = 20
RECENT_CHALLENGES_KEY = "recent_challenges"
CHALLENGE_MEMORY = 8
OWN_TITLE_LOOKBACK = 30
CANVAS_COLOUR_LOOKBACK = 10

CREATIVE_CHALLENGES = (
    "Use a dark background and let one bright colour carry the picture.",
    "Use only warm colours: reds, oranges, ochres.",
    "Use only cool colours: blues, greens, violets.",
    "Build the whole picture from polygons; no ellipses or rectangles.",
    "Build the whole picture from lines of different widths.",
    "Use only circles and ellipses, overlapping.",
    "Put the main shape far off-centre and leave most of the canvas empty.",
    "Fill the canvas edge to edge; leave almost no empty space.",
    "Compose along a strong diagonal from one corner to the opposite one.",
    "Use a strict grid of repeated shapes with one that breaks the pattern.",
    "Work in black, white, and a single accent colour.",
    "Make one shape huge and everything else tiny.",
    "Layer large translucent-looking shapes so they seem to overlap like glass.",
    "Draw a horizon low on the canvas and give most of the space to the sky.",
    "Use complementary colours side by side for maximum contrast.",
    "Use a pale, high-key palette with very soft contrast.",
    "Arrange shapes in a spiral or circle around the centre.",
    "Make the picture symmetrical, then break the symmetry in one place.",
    "Suggest motion: shapes that repeat and shift across the canvas.",
    "Depict a specific object or place from your studies, simplified into shapes.",
)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Cosine similarity of two equal-length vectors; 0.0 when either is all zeros."""
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimensions.")
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def novelty_score(
    embedding: list[float],
    prior: list[tuple[int, list[float]]],
) -> tuple[float, int | None, float | None]:
    """Return (1 - max cosine similarity, nearest artwork id, that similarity).

    Vectors of a different size are skipped. With no comparable prior work the
    piece is fully novel (1.0).
    """
    best_id: int | None = None
    best_similarity: float | None = None
    for artwork_id, vector in prior:
        if len(vector) != len(embedding):
            continue
        similarity = cosine_similarity(embedding, vector)
        if best_similarity is None or similarity > best_similarity:
            best_id, best_similarity = artwork_id, similarity
    if best_similarity is None:
        return 1.0, None, None
    novelty = min(1.0, max(0.0, 1.0 - best_similarity))
    return round(novelty, 4), best_id, round(best_similarity, 4)


def pick_challenge(db, rng: random.Random | None = None) -> str:
    """Choose a creative challenge that has not been used recently."""
    rng = rng or random.Random()
    try:
        recent = json.loads(db.get_state().get(RECENT_CHALLENGES_KEY) or "[]")
    except json.JSONDecodeError:
        recent = []
    fresh = [challenge for challenge in CREATIVE_CHALLENGES if challenge not in recent]
    challenge = rng.choice(fresh or list(CREATIVE_CHALLENGES))
    db.set_state(RECENT_CHALLENGES_KEY, json.dumps([*recent, challenge][-CHALLENGE_MEMORY:]))
    return challenge


def _hex_to_rgb(value: Any) -> tuple[int, int, int] | None:
    if not isinstance(value, str):
        return None
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return None
    try:
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return None


def _recent(prior: list[tuple[int, list[float]]]) -> list[tuple[int, list[float]]]:
    """The newest RECENT_WORKS_COMPARED stored fingerprints (higher id is newer)."""
    return sorted(prior, key=lambda item: item[0])[-RECENT_WORKS_COMPARED:]


PIXEL_GRID_MODEL = "rgb-grid-8x8-centred"
# Colours this close to mid-grey have almost no direction, so they compare badly.
MIN_COLOUR_STRENGTH = 0.25
CANVAS_COLOUR_SHORTLIST = 8


def _channel_sums(vector: list[float]) -> tuple[float, float, float] | None:
    """Per-channel sums of an 8x8 RGB grid vector (r, g, b interleaved)."""
    if len(vector) != 8 * 8 * 3:
        return None
    return (sum(vector[0::3]), sum(vector[1::3]), sum(vector[2::3]))


def pick_canvas_colour(db, rng: random.Random | None = None, candidates: int = 200) -> str:
    """Choose a canvas colour unlike every earlier work, as the novelty check sees it.

    The background fills most of a small abstract picture, so a model that keeps
    reusing the same colours keeps making near-copies. Each candidate colour is
    scored as a plain canvas of that colour against the stored fingerprints of
    all past works (and the backgrounds of recent drafts), using the same centred
    pixel-grid measure as the novelty check, and the most distinct one is chosen.
    """
    rng = rng or random.Random()
    references = [
        sums for _, vector in _recent(db.artwork_embeddings(PIXEL_GRID_MODEL))
        if (sums := _channel_sums(vector)) is not None
    ]
    for artwork in db.list_artworks(limit=CANVAS_COLOUR_LOOKBACK):
        rgb = _hex_to_rgb((artwork["params"].get("plan") or {}).get("background"))
        if rgb:  # a recent draft without a fingerprint: compare its background
            references.append(tuple(64 * (value / 255 - 0.5) for value in rgb))
    scored: list[tuple[float, tuple[int, ...]]] = []
    for _ in range(candidates):
        colour = tuple(rng.randrange(256) for _ in range(3))
        centred = [value / 255 - 0.5 for value in colour]
        strength = math.sqrt(sum(value * value for value in centred))
        if strength < MIN_COLOUR_STRENGTH:
            continue
        nearest = -1.0
        for sums in references:
            norm = math.sqrt(sum(value * value for value in sums)) or 1.0
            cosine = sum(c * t for c, t in zip(centred, sums)) / (strength * norm)
            nearest = max(nearest, cosine)
        scored.append((-nearest if references else 0.0, colour))
    if not scored:
        return "#2850c8"
    # Pick among the most distinct few, so successive sketches do not all land on
    # the single best hue.
    scored.sort(reverse=True)
    colour = rng.choice(scored[:CANVAS_COLOUR_SHORTLIST])[1]
    return "#{:02x}{:02x}{:02x}".format(*colour)


def own_recent_titles(db) -> list[str]:
    """Titles of the studio's recent works, newest first."""
    titles = []
    for artwork in db.list_artworks(limit=OWN_TITLE_LOOKBACK):
        title = (artwork["params"].get("plan") or {}).get("title")
        if isinstance(title, str) and title.strip():
            titles.append(title.strip())
    return titles


def recent_work_summaries(db, limit: int = 5) -> list[dict[str, Any]]:
    """What the studio's recent works look like, so a new one can differ."""
    summaries = []
    for artwork in db.list_artworks(limit=limit):
        plan = artwork["params"].get("plan") or {}
        operations = plan.get("operations") or []
        summaries.append(
            {
                "title": plan.get("title"),
                "subject": plan.get("subject") or None,
                "background": plan.get("background"),
                "composition": str(plan.get("composition") or "")[:200],
                "shapes": sorted({str(op.get("kind")) for op in operations if isinstance(op, dict)}),
            }
        )
    return summaries


def recent_subjects(db, limit: int = 20) -> list[str]:
    """The subjects of the studio's latest works, newest first."""
    subjects = []
    for artwork in db.list_artworks(limit=limit):
        subject = str((artwork["params"].get("plan") or {}).get("subject") or "").strip()
        if subject:
            subjects.append(subject)
    return subjects


def reject_recent_subject(subject: str, own_subjects: list[str]) -> None:
    """Refuse to paint again a subject the studio painted recently."""
    normalized = " ".join(subject.casefold().split())
    for used in own_subjects:
        if normalized and normalized == " ".join(used.casefold().split()):
            raise ValueError(
                f"you recently painted '{used[:120]}'; choose a different subject"
            )


def reject_own_title(title: str, own_titles: list[str]) -> None:
    """Refuse a title the studio has already used for another work."""
    normalized = " ".join(title.casefold().split())
    for used in own_titles:
        if normalized == " ".join(used.casefold().split()):
            raise ValueError(
                f"you already made a work called '{used[:120]}'; give this new work its own title"
            )


def _title_opening(title: str) -> str:
    """The first two words of a title, which a small model keeps copying."""
    words = ["".join(ch for ch in word if ch.isalnum()) for word in title.casefold().split()]
    words = [word for word in words if word]
    return " ".join(words[:2]) if len(words) >= 2 else ""


_TITLE_SMALL_WORDS = {"a", "an", "the", "of", "in", "on", "at", "by", "and", "with", "to", "for"}
TITLE_FROM_SUBJECT_WORDS = 6


def title_from_subject(subject: str) -> str:
    """A short title naming what the picture shows: "a fox in deep snow" -> "Fox in Deep Snow"."""
    def words_of(text: str) -> list[str]:
        words = [word.strip(".,;:!?\"'") for word in text.split()]
        words = [word for word in words if word]
        while words and words[0].casefold() in {"a", "an", "the"}:
            words.pop(0)
        return words

    words = words_of(subject.replace(";", ",").split(",")[0])
    if len(words) < 2:  # "A dynamic, layered composition" names nothing in its first clause
        words = words_of(subject)
    words = words[:TITLE_FROM_SUBJECT_WORDS]
    while len(words) > 1 and words[-1].casefold() in _TITLE_SMALL_WORDS:
        words.pop()  # "Lighthouse on a Rocky Shore at" -> "... Rocky Shore"
    return " ".join(
        word if index and word.casefold() in _TITLE_SMALL_WORDS else word[:1].upper() + word[1:]
        for index, word in enumerate(words)
    )


def own_title(title: str, subject: str, own_titles: list[str]) -> str:
    """The title, or one named after the subject if it starts like a recent title.

    A small model copies "Ethereal Fractals Reimagined" from its memories, and a
    numbered copy says nothing about the picture. Sending the plan back for it
    spent tries that the picture needed, so the title is renamed instead.
    """
    opening = _title_opening(title)
    if opening and any(opening == _title_opening(used) for used in own_titles):
        return title_from_subject(subject) or title
    return title


_REQUEST_FILLER = {
    "the", "and", "for", "with", "from", "into", "onto", "about", "please", "paint",
    "draw", "make", "create", "picture", "painting", "drawing", "sketch", "image",
    "artwork", "some", "that", "this", "very", "like", "want", "show", "showing",
}


def _request_words(text: str) -> set[str]:
    words = ("".join(ch for ch in word if ch.isalnum()) for word in text.casefold().split())
    return {word for word in words if len(word) >= 3 and word not in _REQUEST_FILLER}


def reject_ignored_request(subject: str, request: str) -> None:
    """Refuse a subject that shows none of what the caretaker asked for.

    A request for "cat" must put a cat in the subject; words match on their
    first four letters, so "cats" or "cat's" still counts.
    """
    wanted = _request_words(request)
    if not wanted:
        return
    shown = _request_words(subject)

    def same_word(first: str, second: str) -> bool:
        length = min(4, len(first), len(second))  # words are at least three letters
        return first[:length] == second[:length]

    if any(same_word(word, other) for word in wanted for other in shown):
        return
    raise ValueError(
        f"your caretaker asked for '{request[:120]}', but your subject does not show it; "
        "make that the subject of the picture"
    )


def unused_title(title: str, own_titles: list[str]) -> str:
    """Return the title, numbered ("... II", "... III") if the studio already used it."""
    used = {" ".join(t.casefold().split()) for t in own_titles}
    if " ".join(title.casefold().split()) not in used:
        return title
    # Number the base title, so "Fractals IX" taken becomes "Fractals X", not "Fractals IX II".
    words = title.split()
    while len(words) > 1 and words[-1] in _NUMBERS:
        words.pop()
    base = " ".join(words)
    for number in range(2, 1000):
        candidate = f"{base[:90].rstrip()} {_roman(number)}"
        if " ".join(candidate.casefold().split()) not in used:
            return candidate
    return f"{title[:80].rstrip()} {random.randrange(10**6)}"


def _roman(number: int) -> str:
    numerals = ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
    out = ""
    for value, letters in numerals:
        while number >= value:
            out, number = out + letters, number - value
    return out


_NUMBERS = {_roman(n) for n in range(2, 100)}


def ensure_artwork_embeddings(ctx: dict[str, Any], embedder) -> None:
    """Fingerprint critiqued works that lack a vector from the current embedder."""
    db = ctx["db"]
    project_root = Path(ctx["project_root"]).resolve()
    for artwork in db.critiqued_without_embedding(embedder.model_name):
        image_path = (project_root / artwork["path"]).resolve()
        if image_path.is_file():
            db.add_artwork_embedding(
                int(artwork["id"]), embedder.embed(image_path), embedder.model_name
            )


def plan_novelty(plan: ArtworkPlan, ctx: dict[str, Any]) -> tuple[float, dict[str, Any] | None]:
    """Render a plan and compare it with past work: (novelty, nearest artwork or None)."""
    db = ctx["db"]
    embedder = ctx["get_image_embedder"]()
    ensure_artwork_embeddings(ctx, embedder)
    prior = _recent(db.artwork_embeddings(embedder.model_name))
    known = {artwork_id for artwork_id, _ in prior}
    project_root = Path(ctx["project_root"]).resolve()
    for draft in db.uncritiqued_artworks(limit=RECENT_DRAFTS_COMPARED):
        image_path = (project_root / draft["path"]).resolve()
        if int(draft["id"]) not in known and image_path.is_file():
            prior.append((int(draft["id"]), embedder.embed(image_path)))
    if not prior:
        return 1.0, None
    image_bytes = ctx["get_sketch_renderer"]().render(plan, size=ctx["image_size"])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "candidate.png"
        path.write_bytes(image_bytes)
        embedding = embedder.embed(path)
    novelty, nearest_id, _ = novelty_score(embedding, prior)
    nearest = db.get_artwork(nearest_id) if nearest_id is not None else None
    return novelty, nearest

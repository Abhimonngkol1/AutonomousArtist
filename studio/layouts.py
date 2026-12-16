"""Named composition layouts the artist builds a picture on.

A small model places shapes almost at random (often all along the top), so
each new sketch is given one layout: a short description plus a few regions of
the 0-1000 grid where its main shapes belong. Layouts rotate so recent works do
not share one, and layouts on works the caretaker liked come up more often.
The plan is checked against the layout's regions; a plan that ignores them is
sent back once with the reason, and accepted on the last try.
"""

import math
import random
from typing import Any

from .backends.imagegen import ArtworkPlan

Box = tuple[int, int, int, int]

LAYOUTS: dict[str, dict[str, Any]] = {
    "horizon": {
        "description": (
            "a horizon divides the picture about 60% of the way down: sky or open space "
            "above, ground or water below, and one main feature standing on or near the "
            "horizon to one side"
        ),
        "regions": {"upper space": (0, 0, 1000, 600), "ground": (0, 600, 1000, 1000),
                    "main feature": (520, 300, 880, 720)},
    },
    "thirds": {
        "description": (
            "rule of thirds: the main form near the upper-right third intersection, a "
            "smaller counterweight near the lower-left one, open space between them"
        ),
        "regions": {"main form": (520, 180, 820, 480), "counterweight": (180, 520, 480, 820)},
    },
    "diagonal": {
        "description": (
            "a strong diagonal movement rising from the bottom-left corner to the "
            "top-right corner, with shapes stepping along it"
        ),
        "regions": {"start": (0, 600, 400, 1000), "middle": (300, 300, 700, 700),
                    "end": (600, 0, 1000, 400)},
    },
    "centred": {
        "description": (
            "one dominant form in the centre, nearly symmetrical, with quiet space "
            "around it and small accents near the edges"
        ),
        "regions": {"centre": (300, 300, 700, 700)},
    },
    "bands": {
        "description": (
            "three horizontal layers stacked like a distant landscape: a far band at "
            "the top, a middle band, and a near band at the bottom, each with its own "
            "shapes and value"
        ),
        "regions": {"far band": (0, 0, 1000, 350), "middle band": (0, 330, 1000, 670),
                    "near band": (0, 650, 1000, 1000)},
    },
    "columns": {
        "description": (
            "tall vertical forms rising from the bottom edge, two or three of different "
            "heights, with sky or space between them"
        ),
        "regions": {"left form": (80, 150, 450, 1000), "right form": (550, 150, 920, 1000)},
    },
    "pattern": {
        "description": (
            "a repeating pattern of similar shapes in rows and columns over the whole "
            "canvas, with one deliberate break in the rhythm"
        ),
        "regions": {"top-left": (0, 0, 500, 500), "top-right": (500, 0, 1000, 500),
                    "bottom-left": (0, 500, 500, 1000), "bottom-right": (500, 500, 1000, 1000)},
    },
    "frame": {
        "description": (
            "shapes gather around the edges and corners, framing an open, lighter "
            "centre with one small focal shape in it"
        ),
        "regions": {"top edge": (0, 0, 1000, 260), "bottom edge": (0, 740, 1000, 1000),
                    "focal shape": (380, 380, 620, 620)},
    },
}

# Layouts used by this many of the newest works are not offered again yet.
RECENT_LAYOUTS_AVOIDED = 3
# Share of a layout's regions that must hold a shape.
REGION_SHARE_NEEDED = 0.66
BACKDROP_SHARE = 0.6


def describe_layout(name: str) -> dict[str, Any]:
    """The layout as the drawing prompt shows it."""
    layout = LAYOUTS[name]
    return {
        "name": name,
        "description": layout["description"],
        "regions_for_main_shapes": {role: list(box) for role, box in layout["regions"].items()},
    }


def _liking(db) -> dict[str, float]:
    """Net caretaker likes per layout."""
    net: dict[str, float] = {}
    for artwork in db.caretaker_ratings(limit=40):
        name = artwork["params"].get("layout")
        if name in LAYOUTS:
            net[name] = net.get(name, 0.0) + (1 if artwork["caretaker_rating"] > 0 else -1)
    return net


def pick_layout(db, rng: random.Random | None = None) -> str:
    """A layout not used lately, favouring ones the caretaker liked."""
    rng = rng or random.Random()
    recent = [
        artwork["params"].get("layout")
        for artwork in db.list_artworks(limit=RECENT_LAYOUTS_AVOIDED)
    ]
    names = [name for name in LAYOUTS if name not in recent] or list(LAYOUTS)
    liking = _liking(db)
    weights = [max(0.3, 1.0 + 0.5 * liking.get(name, 0.0)) for name in names]
    return rng.choices(names, weights=weights, k=1)[0]


def _is_backdrop(operation) -> bool:
    xs = [point[0] for point in operation.points]
    ys = [point[1] for point in operation.points]
    return (max(xs) - min(xs)) * (max(ys) - min(ys)) >= BACKDROP_SHARE * 1000 * 1000


def empty_regions(plan: ArtworkPlan, name: str) -> list[str]:
    """Regions of the layout where no shape (other than a backdrop) is centred."""
    centres = []
    for operation in plan.operations:
        if _is_backdrop(operation):
            continue
        xs = [point[0] for point in operation.points]
        ys = [point[1] for point in operation.points]
        centres.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
    empty = []
    for role, (x1, y1, x2, y2) in LAYOUTS[name]["regions"].items():
        if not any(x1 <= x <= x2 and y1 <= y <= y2 for x, y in centres):
            empty.append(role)
    return empty


def check_layout(plan: ArtworkPlan, name: str) -> None:
    """Raise ValueError when the plan leaves too many of the layout's regions empty."""
    regions = LAYOUTS[name]["regions"]
    empty = empty_regions(plan, name)
    needed = math.ceil(REGION_SHARE_NEEDED * len(regions))
    if len(regions) - len(empty) < needed:
        missing = ", ".join(f"{role} {list(regions[role])}" for role in empty)
        raise ValueError(
            f"the plan does not follow the '{name}' layout: nothing is placed in {missing}; "
            "put main shapes inside those regions"
        )

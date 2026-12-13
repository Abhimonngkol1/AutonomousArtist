"""The artist's critique looks blind, and your ratings reach its prompts."""

import json
from pathlib import Path

import pytest
from test_phase4 import ScriptedLLM, experiment, forced, make_scheduler, studio_root  # noqa: F401
from test_webui import PanelClient, panel  # noqa: F401

from studio.backends.vision import VisionNotes
from studio.caretaker import caretaker_taste
from studio.db import Database


class SpyVision:
    def __init__(self):
        self.sources: list[dict] = []

    def analyze(self, image_path: Path, source: dict) -> VisionNotes:
        self.sources.append(source)
        return VisionNotes(
            composition="Two circles near the top.",
            palette="Blue and orange.",
            technique="Flat shapes.",
            mood="Quiet.",
            what_i_could_learn="Spacing.",
        )


def test_critique_looks_without_the_title_and_records_intent(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    artwork_id = experiment(scheduler)
    title = scheduler.db.get_artwork(artwork_id)["params"]["plan"]["title"]
    spy = SpyVision()
    scheduler.vision = spy

    event = forced(scheduler, "critique", artwork_id)

    assert event["status"] == "ok", event["error"]
    assert spy.sources and all(title not in json.dumps(s) for s in spy.sources)
    critique = scheduler.db.get_artwork(artwork_id)["critique"]
    assert critique["matches_intent"] in {"yes", "partly", "no"}
    assert "intent_gap" in critique


def test_ratings_are_stored_cleared_and_validated(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    first, second = experiment(scheduler), experiment(scheduler)
    db = scheduler.db

    db.rate_artwork(first, 1, "  love   the warm light ")
    db.rate_artwork(second, -1)
    taste = caretaker_taste(db)

    assert [t["artwork_id"] for t in taste] == [second, first]
    assert taste[0]["my_caretaker"] == "did not like it" and taste[0]["their_comment"] is None
    assert taste[1]["my_caretaker"] == "liked it" and "love the warm light" in taste[1]["their_comment"]
    db.rate_artwork(second, None)
    assert db.get_artwork(second)["caretaker_rating"] is None
    assert [t["artwork_id"] for t in caretaker_taste(db)] == [first]
    with pytest.raises(ValueError):
        db.rate_artwork(first, 5)


def test_taste_reaches_planning_and_reflection(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    liked = experiment(scheduler)
    scheduler.db.rate_artwork(liked, 1, "more of this softness")
    llm = ScriptedLLM()
    scheduler.llm = scheduler.decision.backend = llm

    experiment(scheduler)
    forced(scheduler, "reflect")

    plan = next(r for r in llm.requests if r.get("task") == "artwork_plan")
    assert "more of this softness" in plan["user_prompt"]
    assert "my_caretakers_taste" in plan["system_prompt"]
    reflection = next(r for r in llm.requests if r.get("task") == "reflection")
    assert "more of this softness" in reflection["user_prompt"]


def test_unrated_studio_sends_no_taste(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    llm = ScriptedLLM()
    scheduler.llm = scheduler.decision.backend = llm
    experiment(scheduler)
    plan = next(r for r in llm.requests if r.get("task") == "artwork_plan")
    assert "my_caretakers_taste" not in plan["user_prompt"]


def test_panel_rates_artworks(panel: PanelClient) -> None:  # noqa: F811
    panel.run("experiment")
    art = panel.get("/api/artworks")[0]
    assert art["caretaker_rating"] is None

    status, _ = panel.post(f"/api/artworks/{art['id']}/rate", {"rating": "up", "comment": "Lovely"})
    assert status == 200
    rated = panel.get(f"/api/artworks/{art['id']}")
    assert rated["caretaker_rating"] == 1 and rated["caretaker_comment"] == "Lovely"

    assert panel.post(f"/api/artworks/{art['id']}/rate", {"rating": "meh"})[0] == 400
    assert panel.post("/api/artworks/9999/rate", {"rating": "up"})[0] == 400
    assert panel.post(f"/api/artworks/{art['id']}/rate", {"rating": "clear"})[0] == 200
    assert panel.get(f"/api/artworks/{art['id']}")["caretaker_rating"] is None

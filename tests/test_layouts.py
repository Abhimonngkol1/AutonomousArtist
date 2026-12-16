"""Composition layouts: picking, checking, and how they reach the prompts."""

import json
import random
from pathlib import Path

import pytest
from test_phase4 import ScriptedLLM, experiment, forced, make_scheduler, studio_root  # noqa: F401

from studio.backends.imagegen import ArtworkPlan
from studio.layouts import LAYOUTS, check_layout, empty_regions, pick_layout


def plan_with(boxes: list[list[int]]) -> ArtworkPlan:
    return ArtworkPlan.model_validate({
        "title": "T", "artist_note": "n", "composition": "c", "background": "#101010",
        "operations": [
            {"kind": "gradient", "points": [[0, 0], [1000, 1000]], "fill": "#000000"},
            *({"kind": "ellipse", "points": [b[:2], b[2:]], "fill": "#ff0000"} for b in boxes),
        ],
    })


def test_a_plan_that_fills_the_regions_passes_and_one_that_does_not_is_told_why() -> None:
    good = plan_with([[0, 0, 1000, 500], [0, 700, 1000, 1000], [600, 400, 800, 600]])
    check_layout(good, "horizon")
    bad = plan_with([[0, 0, 300, 200]])
    assert "ground" in empty_regions(bad, "horizon")
    with pytest.raises(ValueError, match="horizon"):
        check_layout(bad, "horizon")


def test_the_backdrop_does_not_count_as_filling_a_region() -> None:
    assert empty_regions(plan_with([]), "centred") == ["centre"]


def test_recent_layouts_are_avoided_and_liked_ones_favoured(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    ids = [experiment(scheduler) for _ in range(3)]
    recent = {scheduler.db.get_artwork(i)["params"]["layout"] for i in ids}
    assert recent <= set(LAYOUTS)
    picks = {pick_layout(scheduler.db, random.Random(seed)) for seed in range(40)}
    assert not picks & recent

    liked = scheduler.db.get_artwork(ids[0])["params"]["layout"]
    for artwork_id in ids:
        scheduler.db.rate_artwork(artwork_id, 1)
    from studio.layouts import _liking

    assert _liking(scheduler.db)[liked] >= 1


def test_experiment_gives_the_layout_to_the_model_and_the_critic(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    llm = ScriptedLLM()
    scheduler.llm = scheduler.decision.backend = llm
    artwork_id = experiment(scheduler)
    layout = scheduler.db.get_artwork(artwork_id)["params"]["layout"]

    plan_request = next(r for r in llm.requests if r.get("task") == "artwork_plan")
    assert json.loads(plan_request["user_prompt"].split("\n")[0])["layout"]["name"] == layout
    forced(scheduler, "critique", artwork_id)
    critique_request = next(r for r in llm.requests if r.get("task") == "critique")
    assert LAYOUTS[layout]["description"][:40] in critique_request["user_prompt"]

    event = forced(scheduler, "develop", artwork_id)
    revision = event["result"]["data"]["artwork_id"]
    assert scheduler.db.get_artwork(revision)["params"]["layout"] == layout


def test_a_plan_ignoring_the_layout_is_sent_back_once(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    stub = ScriptedLLM()
    ignoring = json.dumps({
        "title": "Corner", "artist_note": "n", "composition": "c", "background": "#202020",
        "operations": [{"kind": "ellipse", "points": [[10, 10], [60, 60]], "fill": "#ff0000"}],
    })
    calls = []

    def first_ignores(context):
        calls.append(context)
        return ignoring if len(calls) == 1 else stub.stub.generate(context)

    llm = ScriptedLLM({"artwork_plan": first_ignores})
    scheduler.llm = scheduler.decision.backend = llm
    experiment(scheduler)
    assert len(calls) == 2
    assert "layout" in calls[1]["user_prompt"].split("previous response was rejected")[1]

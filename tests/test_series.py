"""Series of related works: several open at once, turns, revisions, ending, and the break after."""

import json
from pathlib import Path

import pytest
from test_phase4 import ScriptedLLM, experiment, forced, make_scheduler, studio_root  # noqa: F401

from studio.db import MAX_OPEN_SERIES
from studio.series import WORKS_BETWEEN_SERIES, open_series_progress, series_progress


def start(scheduler, theme: str = "Tides of warm light", size: int = 3) -> dict:
    scheduler.run_tick(force_action="start_series", action_params={"theme": theme, "size": size})
    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "ok", event["error"]
    return event["result"]["data"]


def nudges(scheduler) -> dict[str, str]:
    return {
        item["name"]: item["nudge"]
        for item in scheduler.action_availability()
        if item["nudge"]
    }


def test_a_series_is_started_filled_and_finished(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    llm = ScriptedLLM()
    scheduler.llm = scheduler.decision.backend = llm

    data = start(scheduler, size=3)
    assert data["theme"] == "Tides of warm light" and data["planned_count"] == 3
    allowed = {i["name"]: i["allowed"] for i in scheduler.action_availability()}
    assert allowed["start_series"] is True and allowed["end_series"] is True
    assert "end_series" in nudges(scheduler)  # it may not drop the series halfway
    assert "start_series" in nudges(scheduler)  # its first part comes first

    # Parts and free sketches take turns: part, free, part, free, part.
    made = [experiment(scheduler) for _ in range(5)]
    ids = made[0::2]
    for artwork_id in ids:
        assert scheduler.db.get_artwork(artwork_id)["series_id"] == data["series_id"]
    for artwork_id in made[1::2]:
        assert scheduler.db.get_artwork(artwork_id)["series_id"] is None
    plan_request = [r for r in llm.requests if r.get("task") == "artwork_plan"][0]
    assert "Tides of warm light" in plan_request["user_prompt"]
    assert "my_series" in plan_request["system_prompt"]
    assert series_progress(scheduler.db, data["series_id"])["complete"]
    assert "experiment" in nudges(scheduler)
    assert "end_series" not in nudges(scheduler)

    forced(scheduler, "critique", ids[0])
    forced(scheduler, "critique", ids[-1])
    event = forced(scheduler, "end_series")
    assert event["status"] == "ok", event["error"]
    result = event["result"]["data"]
    assert result["status"] == "finished" and result["works"] == 3
    assert result["first_critique_score"] is not None
    reflection_request = next(r for r in llm.requests if r.get("task") == "series_reflection")
    assert json.loads(reflection_request["user_prompt"])["last_critique_score"] is not None
    assert series_progress(scheduler.db, data["series_id"]) is None
    assert open_series_progress(scheduler.db) == []
    assert any(e["kind"] == "series" for e in scheduler.db.last_diary_entries(5))
    assert any("From my series" in m["text"] for m in scheduler.db.all_memories())

    # After a series, a few free sketches come before the next one.
    scheduler.db.set_state("energy", "100")
    assert "start_series" in nudges(scheduler)
    free = experiment(scheduler)
    assert scheduler.db.get_artwork(free)["series_id"] is None
    for _ in range(WORKS_BETWEEN_SERIES - 1):
        experiment(scheduler)
    assert "start_series" not in nudges(scheduler)


def test_ending_early_abandons_and_revisions_stay_in_the_series(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    data = start(scheduler, size=4)
    part = experiment(scheduler)

    event = forced(scheduler, "develop", part)
    assert event["status"] == "ok", event["error"]
    revision = event["result"]["data"]["artwork_id"]
    assert scheduler.db.get_artwork(revision)["series_id"] == data["series_id"]
    assert series_progress(scheduler.db, data["series_id"])["works_made"] == 1  # a revision is not a new part

    event = forced(scheduler, "end_series")
    assert event["result"]["data"]["status"] == "abandoned"
    assert scheduler.db.get_series(data["series_id"])["status"] == "abandoned"


def test_several_series_go_on_side_by_side(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    first = start(scheduler, theme="Harbour fog")["series_id"]
    a1 = experiment(scheduler)
    second = start(scheduler, theme="Orchard at noon")["series_id"]
    assert scheduler.db.get_series(first)["status"] == "open"  # nothing was dropped

    b1 = experiment(scheduler)  # the new series gets its first part straight away
    free = experiment(scheduler)
    scheduler.db.set_state("energy", "100")
    a2 = experiment(scheduler)  # then the series worked on longest ago
    assert [scheduler.db.get_artwork(i)["series_id"] for i in (a1, b1, free, a2)] == [
        first, second, None, first
    ]
    assert [p["works_made"] for p in open_series_progress(scheduler.db)] == [2, 1]

    # A revision stays in its own series, not whichever series is newest.
    event = forced(scheduler, "develop", a1)
    assert event["status"] == "ok", event["error"]
    assert scheduler.db.get_artwork(event["result"]["data"]["artwork_id"])["series_id"] == first

    scheduler.db.set_state("energy", "100")
    # A caretaker's prompt always joins a series rather than a free sketch.
    scheduler.run_tick(force_action="experiment", action_params={"prompt": "a lighthouse"})
    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "ok", event["error"]
    assert event["result"]["data"]["series_id"] in (first, second)

    context = scheduler._decision_context(scheduler.allowed_actions())
    assert [s["theme"] for s in context["my_series"]] == ["Harbour fog", "Orchard at noon"]


def test_a_chosen_series_can_be_ended_and_the_open_count_is_capped(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    themes = ["Harbour fog", "Orchard at noon", "Glass and rain", "Winter kitchens"][:MAX_OPEN_SERIES]
    ids = [start(scheduler, theme=theme)["series_id"] for theme in themes]
    with pytest.raises(ValueError):
        scheduler.db.start_series("Another", "goal text here", 3)
    assert forced(scheduler, "start_series")["status"] == "error"

    scheduler.run_tick(force_action="end_series", action_params={"series_id": ids[1]})
    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "ok", event["error"]
    assert event["result"]["data"]["series_id"] == ids[1]
    assert [s["status"] for s in map(scheduler.db.get_series, ids)] == ["open", "abandoned", "open"]


def test_series_ideas_come_from_what_the_artist_takes_in(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    liked = experiment(scheduler)
    scheduler.db.rate_artwork(liked, 1, "the soft edges")
    scheduler.db.add_memory("From Composition (Dow), part 2: Notan balances dark and light.")
    llm = ScriptedLLM()
    scheduler.llm = scheduler.decision.backend = llm

    scheduler.run_tick(force_action="start_series")

    request = next(r for r in llm.requests if r.get("task") == "series_plan")
    assert "Notan balances dark and light" in request["user_prompt"]
    assert "the soft edges" in request["user_prompt"]
    assert "topics_i_want_to_explore" in request["user_prompt"]


def test_decision_context_shows_the_series(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    start(scheduler, theme="Quiet grids", size=3)
    allowed = scheduler.allowed_actions()
    context = scheduler._decision_context(allowed)
    assert context["my_series"][0]["theme"] == "Quiet grids"
    assert context["my_series"][0]["works_made"] == 0


def test_numbered_titles_do_not_stack_numerals() -> None:
    from studio.originality import unused_title

    taken = ["Fractals IX", "Fractals II"]
    assert unused_title("Fractals IX", taken) == "Fractals III"
    assert unused_title("Study in C", ["Study in C"]) == "Study in C II"


def test_series_challenge_reads_as_sentences() -> None:
    from studio.series import series_challenge

    text = series_challenge({"works_made": 0, "planned": 3, "theme": "Tides", "goal": "Merge textiles and form"})
    assert "Merge textiles and form. Keep" in text


def test_each_series_has_its_own_catalogue_in_the_gallery(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    start(scheduler, theme="Harbour lights", size=3)
    first = experiment(scheduler)  # the gallery rebuilds itself after the sketch
    page = (studio_root / "data" / "gallery" / "series.html").read_text(encoding="utf-8")
    assert "Harbour lights" in page and "open" in page
    assert f"#{first} · part 1" in page
    assert "1 of 3 planned works" in page
    assert 'href="series.html"' in (studio_root / "data" / "gallery" / "index.html").read_text(
        encoding="utf-8"
    )


def test_a_series_is_not_started_again_while_it_is_open(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    first = start(scheduler, theme="Abstract Forms and Organic Elements")["series_id"]
    scheduler.run_tick(
        force_action="start_series", action_params={"theme": "abstract forms and organic elements"}
    )
    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "skipped"
    assert "already open" in event["result"]["summary"]
    assert [s["id"] for s in scheduler.db.open_series()] == [first]
    start(scheduler, theme="Oku no Hosomichi")  # a different theme is fine

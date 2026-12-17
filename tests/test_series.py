"""Series of related works: start, parts, revisions, ending, and the break after."""

import json
from pathlib import Path

import pytest
from test_phase4 import ScriptedLLM, experiment, forced, make_scheduler, studio_root  # noqa: F401

from studio.series import WORKS_BETWEEN_SERIES, series_progress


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
    assert allowed["start_series"] is False and allowed["end_series"] is True
    assert "end_series" in nudges(scheduler)  # nothing made yet

    ids = [experiment(scheduler) for _ in range(3)]
    for artwork_id in ids:
        assert scheduler.db.get_artwork(artwork_id)["series_id"] == data["series_id"]
    plan_request = [r for r in llm.requests if r.get("task") == "artwork_plan"][0]
    assert "Tides of warm light" in plan_request["user_prompt"]
    assert "my_series" in plan_request["system_prompt"]
    assert series_progress(scheduler.db)["complete"]
    assert "experiment" in nudges(scheduler)

    forced(scheduler, "critique", ids[0])
    forced(scheduler, "critique", ids[-1])
    event = forced(scheduler, "end_series")
    assert event["status"] == "ok", event["error"]
    result = event["result"]["data"]
    assert result["status"] == "finished" and result["works"] == 3
    assert result["first_critique_score"] is not None
    reflection_request = next(r for r in llm.requests if r.get("task") == "series_reflection")
    assert json.loads(reflection_request["user_prompt"])["last_critique_score"] is not None
    assert series_progress(scheduler.db) is None
    assert any(e["kind"] == "series" for e in scheduler.db.last_diary_entries(5))
    assert any("From my series" in m["text"] for m in scheduler.db.all_memories())

    # After a series, a few free sketches come before the next one.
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
    assert series_progress(scheduler.db)["works_made"] == 1  # a revision is not a new part

    event = forced(scheduler, "end_series")
    assert event["result"]["data"]["status"] == "abandoned"
    assert scheduler.db.get_series(data["series_id"])["status"] == "abandoned"


def test_only_one_series_at_a_time(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    start(scheduler)
    with pytest.raises(ValueError):
        scheduler.db.start_series("Another", "goal text here", 3)
    assert forced(scheduler, "start_series")["status"] == "error"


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
    assert context["my_series"]["theme"] == "Quiet grids"
    assert context["my_series"]["works_made"] == 0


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

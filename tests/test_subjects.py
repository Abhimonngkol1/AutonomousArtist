"""Each work shows a concrete subject the artist chose, painted in its own medium."""

import json
from pathlib import Path

from test_phase4 import ScriptedLLM, experiment, make_scheduler, studio_root  # noqa: F401

import pytest

from studio.actions.artwork_generation import compose_artwork_plan
from studio.originality import reject_ignored_request, title_from_subject
from studio.backends.diffusion import painting_prompt
from studio.backends.imagegen import ArtworkPlan

SHAPES = [
    {"kind": "gradient", "points": [[0, 0], [1000, 1000]], "fill": "#203050", "fill2": "#101010"},
    {"kind": "blob", "points": [[300, 600], [500, 400], [700, 600]], "fill": "#806040"},
    {"kind": "ellipse", "points": [[400, 300], [600, 500]], "fill": "#ff9900"},
]


def plan_json(subject: str = "", medium: str = "", title: str = "Harbour") -> str:
    return json.dumps({
        "title": title, "subject": subject, "medium": medium, "artist_note": "n",
        "composition": "A low sun over water.", "background": "#203050", "operations": SHAPES,
    })


def test_the_painter_is_asked_for_the_subject_in_the_artists_medium() -> None:
    plan = ArtworkPlan.model_validate_json(
        plan_json("an old fisherman mending nets on a pier", "ink sketch")
    )
    prompt = painting_prompt(plan, "painterly illustration")
    assert prompt == "an old fisherman mending nets on a pier, ink sketch"


def test_the_planner_must_name_a_subject_and_medium(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    llm = ScriptedLLM()
    scheduler.llm = scheduler.decision.backend = llm
    artwork_id = experiment(scheduler)
    request = next(r for r in llm.requests if r.get("task") == "artwork_plan")
    assert {"subject", "medium"} <= set(request["response_schema"]["required"])
    assert "recognisable" in request["system_prompt"]
    plan = scheduler.db.get_artwork(artwork_id)["params"]["plan"]
    assert plan["subject"] and plan["medium"]
    # A small model held to the schema leaves optional colours out, so every
    # shape must be given one (qwen left gradients and glows uncoloured).
    operation = request["response_schema"]["$defs"]["DrawingOperation"]
    assert "fill" in operation["required"]
    assert operation["properties"]["fill"]["type"] == "string"
    assert "anyOf" not in operation["properties"]["fill"]


def test_a_recently_painted_subject_is_sent_back(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    heron = plan_json("a heron in a misty river", "watercolour", "Heron")
    scheduler.llm = scheduler.decision.backend = ScriptedLLM({"artwork_plan": heron})
    experiment(scheduler)

    llm = ScriptedLLM()
    calls = []

    def repeat_first(context):
        calls.append(context)
        if len(calls) <= 2:  # the first try may be sent back for its layout instead
            return plan_json("A Heron in a  misty river", "oil painting", "Heron Again")
        return llm.stub.generate(context)

    scheduler.llm = scheduler.decision.backend = ScriptedLLM({"artwork_plan": repeat_first})
    artwork_id = experiment(scheduler)
    assert any("choose a different subject" in c["user_prompt"] for c in calls[1:])
    assert "heron" not in scheduler.db.get_artwork(artwork_id)["params"]["plan"]["subject"]


def test_a_revision_that_forgets_the_subject_keeps_its_parents(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    parent = json.loads(plan_json("a heron in a misty river", "watercolour"))
    context = {
        "db": scheduler.db,
        "memory": type("NoMemory", (), {"search": lambda self, q, k: []})(),
        "generate_llm": lambda _request: plan_json(title="Heron, Later"),
    }
    plan = compose_artwork_plan("", "revision", context, parent_plan=parent)
    assert (plan.subject, plan.medium) == ("a heron in a misty river", "watercolour")


def test_your_prompt_decides_the_subject(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    calls = []

    def ignore_then_obey(context):
        calls.append(context)
        if len(calls) <= 2:  # the first try may be sent back for its layout instead
            return plan_json("white fabric draped across a landscape", "watercolour", "Drape")
        return plan_json("a cat asleep on a sunny windowsill", "ink sketch", "Window Cat")

    scheduler.llm = scheduler.decision.backend = ScriptedLLM({"artwork_plan": ignore_then_obey})
    scheduler.run_tick(force_action="experiment", action_params={"prompt": "cat"})
    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "ok", event["error"]

    sent = json.loads(calls[0]["user_prompt"])
    assert sent["my_caretakers_request"] == "cat"
    assert not sent["user_direction"]  # not wrapped as untrusted reference text
    assert "my_caretakers_request" in calls[0]["system_prompt"]
    assert any("your caretaker asked for 'cat'" in c["user_prompt"] for c in calls[1:])
    plan = scheduler.db.get_artwork(event["result"]["data"]["artwork_id"])["params"]["plan"]
    assert "cat" in plan["subject"]


def test_a_prompt_the_artist_wrote_itself_is_not_a_request() -> None:
    requests = []

    def capture(request):
        requests.append(request)
        return plan_json("a heron in a misty river", "watercolour", "Heron")

    context = {
        "db": type("NoDb", (), {
            "latest_statement": lambda self: "",
            "recent_studies": lambda self, limit: [],
            "caretaker_ratings": lambda self, limit: [],
        })(),
        "memory": type("NoMemory", (), {"search": lambda self, q, k: []})(),
        "generate_llm": capture,
        "params_from_model": True,
    }
    compose_artwork_plan("explore rhythm in blue", "sketch", context)
    sent = json.loads(requests[0]["user_prompt"])
    assert "my_caretakers_request" not in sent
    assert "explore rhythm in blue" in sent["user_direction"]


def test_request_words_match_loosely() -> None:
    reject_ignored_request("three cats on a fence", "cat")
    reject_ignored_request("a lion pacing in a modern zoo", "reimagine of modern zoo animal")
    reject_ignored_request("anything", "please paint a")  # nothing concrete was asked
    with pytest.raises(ValueError, match="caretaker asked for"):
        reject_ignored_request("white fabric over a landscape", "cat")


def test_a_title_copied_from_an_earlier_work_is_named_after_the_subject(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    first = plan_json("a heron in a misty river", "watercolour", "Ethereal Fractals")
    scheduler.llm = scheduler.decision.backend = ScriptedLLM({"artwork_plan": first})
    experiment(scheduler)

    calls = []

    def copied_title(context):
        calls.append(context)
        return plan_json("a fox in deep snow, ears up", "charcoal", "Ethereal Fractals Reimagined")

    scheduler.llm = scheduler.decision.backend = ScriptedLLM({"artwork_plan": copied_title})
    artwork_id = experiment(scheduler)
    # Renamed, without spending a try on it.
    assert scheduler.db.get_artwork(artwork_id)["params"]["plan"]["title"] == "Fox in Deep Snow"
    assert not any("title" in c["user_prompt"].split("rejected:")[-1] for c in calls[1:])


def test_titles_from_subjects() -> None:
    assert title_from_subject("a cat asleep on a sunny windowsill") == "Cat Asleep on a Sunny Windowsill"
    assert title_from_subject("The old pier at dawn; gulls overhead") == "Old Pier at Dawn"
    assert title_from_subject("") == ""



def test_a_title_is_not_cut_to_one_word() -> None:
    # qwen's subject "A dynamic, layered composition..." was renamed just "Dynamic".
    subject = "A dynamic, layered composition featuring translucent, overlapping shapes"
    assert title_from_subject(subject) == "Dynamic Layered Composition Featuring Translucent Overlapping"

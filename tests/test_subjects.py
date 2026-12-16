"""Each work shows a concrete subject the artist chose, painted in its own medium."""

import json
from pathlib import Path

from test_phase4 import ScriptedLLM, experiment, make_scheduler, studio_root  # noqa: F401

from studio.actions.artwork_generation import compose_artwork_plan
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

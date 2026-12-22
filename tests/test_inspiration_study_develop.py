"""Galleries, choosing inspiration, deeper study, real revisions, and behaviour nudges."""

import json
import random
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from conftest import write_offline_config
from PIL import Image

from studio.actions.artwork_generation import plan_changes
from studio.backends.imagegen import ArtworkPlan
from studio.backends.llm import StubLLM
from studio.config import load_config
from studio.db import Database
from studio.scheduler import Scheduler
from studio.sources.artic import ArticClient
from studio.sources.cma import ClevelandClient
from studio.sources.http import PublicAPIClient, SourceRequestError
from studio.sources.met import MET_OBJECT_API, MET_SEARCH_API, MetClient
from studio.sources.models import ArtworkSource


@pytest.fixture
def studio_root(tmp_path: Path) -> Path:
    write_offline_config(tmp_path / "config.yaml")
    return tmp_path


class ScriptedLLM:
    """Stub LLM with per-task overrides; records every request."""

    def __init__(self, overrides: dict[str, Any] | None = None):
        self.stub = StubLLM(seed=2)
        self.overrides = overrides or {}
        self.requests: list[dict[str, Any]] = []

    def generate(self, context: dict[str, Any]) -> str:
        self.requests.append(context)
        override = self.overrides.get(context.get("task", "decision"))
        if override is None:
            return self.stub.generate(context)
        return override(context) if callable(override) else override


def make_scheduler(root: Path, llm=None) -> Scheduler:
    config, _ = load_config(root / "config.yaml")
    scheduler = Scheduler(config, root, db=Database(root / "data" / "studio.db"), llm=llm)
    scheduler.initialize()
    return scheduler


def last_event(scheduler: Scheduler) -> dict[str, Any]:
    return scheduler.db.last_events(1)[0]


# ---------- galleries ----------
def test_met_searches_v1_1_and_fetches_objects_from_v1() -> None:
    http = Mock(spec=PublicAPIClient)
    http.get_json.side_effect = [
        {"objectIDs": [7]},
        {
            "objectID": 7,
            "isPublicDomain": True,
            "title": "River Landscape",
            "artistDisplayName": "Jan Porcellis",
            "objectDate": "n.d.",
            "medium": "Black chalk",
            "primaryImageSmall": "https://images.metmuseum.org/x.jpg",
        },
    ]
    works = MetClient(http).search("river", limit=1)
    urls = [call.args[0] for call in http.get_json.call_args_list]
    assert urls[0].startswith(f"{MET_SEARCH_API}/search?")
    assert urls[1] == f"{MET_OBJECT_API}/objects/7"
    assert (works[0].date, works[0].medium) == ("n.d.", "Black chalk")


def test_met_shuffles_results_when_given_an_rng() -> None:
    http = Mock(spec=PublicAPIClient)
    ids = list(range(1, 30))
    http.get_json.side_effect = [{"objectIDs": list(ids)}] + [
        {"objectID": i, "isPublicDomain": False} for i in range(25)
    ]
    MetClient(http, rng=random.Random(4)).search("x", limit=1)
    fetched = [int(c.args[0].rsplit("/", 1)[1]) for c in http.get_json.call_args_list[1:]]
    assert fetched != ids[:25]


def test_cleveland_keeps_only_cc0_works_on_its_image_host() -> None:
    http = Mock(spec=PublicAPIClient)
    good = {
        "id": 1, "title": "Good", "share_license_status": "CC0",
        "creators": [{"description": "Unknown painter"}], "creation_date": "1800s",
        "technique": "oil", "url": "https://clevelandart.org/art/1",
        "images": {"web": {"url": "https://openaccess-cdn.clevelandart.org/1/1_web.jpg"}},
    }
    copyrighted = {**good, "id": 2, "share_license_status": "Copyrighted"}
    wrong_host = {**good, "id": 3, "images": {"web": {"url": "https://evil.example/x.jpg"}}}
    http.get_json.return_value = {"data": [copyrighted, wrong_host, good]}
    works = ClevelandClient(http).search("x", limit=3)
    assert [w.source_id for w in works] == ["1"]
    assert works[0].artist == "Unknown painter" and works[0].medium == "oil"


def test_artic_browser_check_gives_a_clear_message() -> None:
    http = Mock(spec=PublicAPIClient)
    http.get_json.side_effect = SourceRequestError("HTTP 403", status_code=403)
    with pytest.raises(SourceRequestError, match="blocks automated access"):
        ArticClient(http).search("x", limit=1)


# ---------- choosing inspiration ----------
def candidates(n: int = 4) -> list[ArtworkSource]:
    return [
        ArtworkSource(
            provider="met", source_id=str(i), title=f"Work {i}", artist=f"Painter {i}",
            page_url=f"https://www.metmuseum.org/art/collection/search/{i}",
            image_url=f"https://images.metmuseum.org/{i}.jpg", license="CC0",
            date="1650", medium="oil on canvas",
        )
        for i in range(n)
    ]


class FakeGallery:
    def __init__(self, records: list[ArtworkSource]):
        self.records = records
        self.saved: list[tuple[ArtworkSource, dict]] = []

    def browse(self, provider: str, query: str, size: int) -> list[ArtworkSource]:
        return self.records[:size]

    def save_artwork_image(self, record: ArtworkSource, metadata: dict) -> dict:
        self.saved.append((record, metadata))
        return {
            "id": len(self.saved), "title": record.title, "artist": record.artist,
            "local_path": f"data/sources/{record.source_id}.jpg", "metadata": metadata,
        }


def test_artist_chooses_from_the_gallery_with_reasons(studio_root: Path) -> None:
    pick = json.dumps({"choices": [{"index": 2, "why": "The dark sky feels dramatic."}]})
    llm = ScriptedLLM({"inspiration_pick": pick})
    scheduler = make_scheduler(studio_root, llm)
    gallery = FakeGallery(candidates())
    scheduler.inspiration_service = gallery

    scheduler.run_tick(force_action="seek_inspiration", action_params={"query": "storm", "provider": "met"})

    event = last_event(scheduler)
    assert event["status"] == "ok", event["error"]
    assert [record.title for record, _ in gallery.saved] == ["Work 2"]
    assert gallery.saved[0][1]["why_chosen"] == "The dark sky feels dramatic."
    request = next(r for r in llm.requests if r.get("task") == "inspiration_pick")
    assert "Work 3" in request["user_prompt"] and "oil on canvas" in request["user_prompt"]
    assert request["response_schema"]["$defs"]["InspirationChoice"]["properties"]["index"]["enum"] == [0, 1, 2, 3]
    assert any("dramatic" in m["text"] for m in scheduler.db.all_memories())


def test_a_visit_keeps_up_to_three_works_by_default(studio_root: Path) -> None:
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    scheduler.inspiration_service = FakeGallery(candidates())
    scheduler.run_tick(force_action="seek_inspiration", action_params={"provider": "met"})
    assert last_event(scheduler)["status"] == "ok"
    request = next(r for r in llm.requests if r.get("task") == "inspiration_pick")
    assert request["response_schema"]["properties"]["choices"]["maxItems"] == 3


def test_unreadable_choice_falls_back_to_first_works(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, ScriptedLLM({"inspiration_pick": "{nope"}))
    gallery = FakeGallery(candidates())
    scheduler.inspiration_service = gallery
    scheduler.run_tick(force_action="seek_inspiration", action_params={"count": 2, "provider": "met"})
    assert last_event(scheduler)["status"] == "ok"
    assert [r.title for r, _ in gallery.saved] == ["Work 0", "Work 1"]


def test_empty_gallery_is_skipped(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.inspiration_service = FakeGallery([])
    scheduler.run_tick(force_action="seek_inspiration", action_params={"provider": "cma"})
    assert last_event(scheduler)["status"] == "skipped"


# ---------- study ----------
def test_study_looks_then_reflects_with_the_museum_label(studio_root: Path) -> None:
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    image = studio_root / "data" / "sources" / "met-1.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), "#335577").save(image)
    source_id, _ = scheduler.db.add_source(
        "met", "1", "Stormy Sea", "Painter", "https://www.metmuseum.org/x", "CC0",
        "data/sources/met-1.png",
        metadata={"date": "1650", "medium": "oil on canvas", "why_chosen": "the drama"},
    )

    scheduler.run_tick(force_action="study_artwork")

    event = last_event(scheduler)
    assert event["status"] == "ok", event["error"]
    notes = scheduler.db.get_study(source_id)["notes"]
    assert {"technique", "storytelling", "emotion", "style", "lessons", "idea_to_try"} <= set(notes)
    assert "palette" in notes["observations"]
    request = next(r for r in llm.requests if r.get("task") == "study")
    assert "oil on canvas" in request["user_prompt"] and "the drama" in request["user_prompt"]
    memory = " ".join(m["text"] for m in scheduler.db.all_memories())
    assert "lessons" in memory and "Stormy Sea" in memory


# ---------- develop ----------
def plan_dict(**overrides) -> dict[str, Any]:
    plan = {
        "title": "Base", "artist_note": "n", "composition": "c", "background": "#FFFFFF",
        "operations": [
            {"kind": "line", "points": [[0, 0], [10, 10]], "fill": "#000000"},
            {"kind": "ellipse", "points": [[5, 5], [20, 20]], "fill": "#FF0000"},
        ],
    }
    plan.update(overrides)
    return plan


def test_plan_changes_counts_added_removed_and_background() -> None:
    parent = plan_dict()
    assert plan_changes(parent, ArtworkPlan.model_validate(plan_dict())) == 0
    more = plan_dict(operations=parent["operations"] + [
        {"kind": "line", "points": [[1, 1], [2, 2]], "fill": "#00FF00"}])
    assert plan_changes(parent, ArtworkPlan.model_validate(more)) == 1
    assert plan_changes(parent, ArtworkPlan.model_validate(plan_dict(background="#000000"))) == 1
    assert plan_changes(parent, ArtworkPlan.model_validate(plan_dict(operations=parent["operations"][:1]))) == 1


def test_develop_rejects_a_copy_of_the_parent(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    parent = scheduler.db.developable_artworks(1)[0]
    copy = json.dumps(parent["params"]["plan"])
    llm = ScriptedLLM({"artwork_plan": copy})
    scheduler.llm = scheduler.decision.backend = llm

    scheduler.run_tick(force_action="develop")

    event = last_event(scheduler)
    assert event["status"] == "error"
    assert "changes only 0 operation" in event["error"]
    assert sum(1 for r in llm.requests if r.get("task") == "artwork_plan") == 3
    retry = [r for r in llm.requests if r.get("task") == "artwork_plan"][1]
    assert "changes only 0" in retry["user_prompt"]  # the model is told why


def test_develop_sends_the_critique_and_produces_a_different_image(studio_root: Path) -> None:
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    parent = scheduler.db.developable_artworks(1)[0]
    scheduler.run_tick(force_action="critique")
    llm.overrides["artwork_decision"] = json.dumps({"choice": "revise", "reasoning": "Needs depth."})
    scheduler.run_tick(force_action="decide")

    scheduler.run_tick(force_action="develop")

    event = last_event(scheduler)
    assert event["status"] == "ok", event["error"]
    assert event["result"]["data"]["changes_from_parent"] >= 3
    request = [r for r in llm.requests if r.get("task") == "artwork_plan"][-1]
    assert "feedback_on_parent" in request["user_prompt"]
    assert "Needs depth" in request["user_prompt"]
    assert "REVISION" in request["system_prompt"]
    child = scheduler.db.get_artwork(event["result"]["data"]["artwork_id"])
    parent_pixels = Image.open(studio_root / parent["path"]).tobytes()
    child_pixels = Image.open(studio_root / child["path"]).tobytes()
    assert parent_pixels != child_pixels
    assert event["result"]["data"]["visible_change"] >= 0.05


def test_develop_asks_only_for_additions_after_the_model_copies_the_parent(
    studio_root: Path,
) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    parent_plan = scheduler.db.developable_artworks(1)[0]["params"]["plan"]
    additions = {
        "title": "Base, Deepened", "artist_note": "n", "composition": "c",
        "background": parent_plan["background"],
        "operations": parent_plan["operations"][:1] + [  # a repeated parent shape is dropped
            {"kind": "rectangle", "points": [[100 + 250 * i, 600], [300 + 250 * i, 950]],
             "fill": "#123456"}
            for i in range(3)
        ],
    }

    def answer(request: dict[str, Any]) -> str:
        if "ONLY the NEW shapes" in request["system_prompt"]:
            return json.dumps(additions)
        return json.dumps(parent_plan)  # the small model hands the parent back

    llm = ScriptedLLM({"artwork_plan": answer})
    scheduler.llm = scheduler.decision.backend = llm

    scheduler.run_tick(force_action="develop")

    event = last_event(scheduler)
    assert event["status"] == "ok", event["error"]
    data = event["result"]["data"]
    assert data["added_to_parent"] is True and data["changes_from_parent"] == 3
    child_plan = scheduler.db.get_artwork(data["artwork_id"])["params"]["plan"]
    assert len(child_plan["operations"]) == len(parent_plan["operations"]) + 3
    assert child_plan["title"] == "Base, Deepened"


def test_painting_onto_a_full_parent_makes_room_for_the_new_shapes() -> None:
    from studio.actions.artwork_generation import paint_onto_parent

    dot = lambda i: {"kind": "ellipse", "points": [[i, i], [i + 5, i + 5]], "fill": "#000000"}  # noqa: E731
    parent = plan_dict(operations=[dot(i) for i in range(64)])
    additions = ArtworkPlan.model_validate(plan_dict(operations=[dot(500), dot(600)]))
    merged = paint_onto_parent(parent, additions).model_dump(mode="json")["operations"]
    assert len(merged) == 64
    assert merged[0]["points"][0] == [2, 2]  # the two earliest parent shapes gave way
    assert [op["points"][0] for op in merged[-2:]] == [[500, 500], [600, 600]]


def test_painting_back_only_the_parents_own_shapes_is_named_as_such() -> None:
    from studio.actions.artwork_generation import paint_onto_parent

    sun = {"kind": "ellipse", "points": [[400, 400], [600, 600]], "fill": "#FF9900"}
    parent = plan_dict(operations=[sun])
    with pytest.raises(ValueError, match="already in picture_so_far"):
        paint_onto_parent(parent, ArtworkPlan.model_validate(plan_dict(operations=[sun])))
    # A new background colour alone is still a change.
    recoloured = plan_dict(operations=[sun], background="#102030")
    assert paint_onto_parent(parent, ArtworkPlan.model_validate(recoloured)).background == "#102030"


def test_a_new_full_canvas_shape_goes_under_the_parents_picture() -> None:
    from studio.actions.artwork_generation import paint_onto_parent

    backdrop = {"kind": "rectangle", "points": [[0, 0], [1000, 1000]], "fill": "#111111"}
    sun = {"kind": "ellipse", "points": [[400, 400], [600, 600]], "fill": "#FF9900"}
    parent = plan_dict(operations=[backdrop, sun])
    wash = {"kind": "gradient", "points": [[0, 0], [1000, 1000]], "fill": "#223344",
            "fill2": "#556677"}
    bird = {"kind": "polygon", "points": [[100, 100], [200, 150], [100, 200]], "fill": "#FFFFFF"}
    merged = paint_onto_parent(parent, ArtworkPlan.model_validate(plan_dict(operations=[wash, bird])))
    kinds = [op.kind for op in merged.operations]
    assert kinds == ["rectangle", "gradient", "ellipse", "polygon"]  # the sun stays visible


def test_develop_rejects_a_revision_that_only_adds_thin_lines(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    parent_plan = scheduler.db.developable_artworks(1)[0]["params"]["plan"]
    tweak = dict(parent_plan)
    tweak["operations"] = parent_plan["operations"] + [
        {"kind": "line", "points": [[100, 100 + 40 * i], [400, 100 + 40 * i]], "width": 1,
         "fill": "#000000"}
        for i in range(3)
    ]
    llm = ScriptedLLM({"artwork_plan": json.dumps(tweak)})
    scheduler.llm = scheduler.decision.backend = llm

    scheduler.run_tick(force_action="develop")

    event = last_event(scheduler)
    assert event["status"] == "error"
    assert "of the picture changed" in event["error"]
    retry = [r for r in llm.requests if r.get("task") == "artwork_plan"][1]
    assert "recolour the background or large shapes" in retry["user_prompt"]


def test_own_work_may_not_borrow_a_studied_artworks_title(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    studied = {"title": "Branch Hill Pond, Hampstead"}
    scheduler.db.recent_studies = lambda limit=3: [{**studied, "notes": {"lessons": ["x"]}}]
    plan = json.loads(StubLLM().generate({"task": "artwork_plan", "artwork_stage": "sketch"}))
    borrowed = json.dumps({**plan, "title": "branch hill pond,  hampstead"})
    llm = ScriptedLLM({"artwork_plan": borrowed})
    scheduler.llm = scheduler.decision.backend = llm

    scheduler.run_tick(force_action="experiment")

    event = last_event(scheduler)
    assert event["status"] == "error"
    assert "copies the studied artwork" in event["error"]


# ---------- behaviour nudges ----------
def fixed_decision(action: str):
    return lambda _ctx: json.dumps(
        {"action": action, "reasoning": "Again.", "params": {}, "expected_next": None}
    )


def set_behaviour(root: Path, **values: Any) -> None:
    import yaml

    path = root / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw.setdefault("behaviour", {}).update(values)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")


ALL_RULES_OFF = {
    "max_repeats": 0,
    "max_unreviewed_drafts": 0,
    "max_unstudied_sources": 0,
    "reflect_min_new_events": 0,
    "boredom_decay": 0,
}


def test_repeating_an_action_three_times_nudges_the_artist_away(studio_root: Path) -> None:
    set_behaviour(studio_root, max_unreviewed_drafts=0)
    llm = ScriptedLLM({"decision": fixed_decision("experiment")})
    scheduler = make_scheduler(studio_root, llm)
    for _ in range(3):
        scheduler.run_tick()
    assert [e["action"] for e in scheduler.db.last_events(3)] == ["experiment"] * 3
    availability = {a["name"]: a for a in scheduler.action_availability()}
    assert availability["experiment"]["allowed"] is True
    assert availability["experiment"]["artist_may_choose"] is False
    assert "3 times in a row" in availability["experiment"]["nudge"]

    scheduler.run_tick()  # the model asks for experiment again
    assert last_event(scheduler)["action"] == "rest"  # not offered; falls back
    scheduler.run_tick(force_action="experiment")  # you can still run it
    assert last_event(scheduler)["status"] == "ok"


def test_rest_is_never_nudged(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, ScriptedLLM({"decision": fixed_decision("rest")}))
    for _ in range(4):
        scheduler.run_tick()
    rest = next(a for a in scheduler.action_availability() if a["name"] == "rest")
    assert rest["artist_may_choose"] is True
    assert scheduler.boredom().of("rest") == 0.0


def test_unreviewed_drafts_block_new_work_until_critiqued(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    for _ in range(3):
        scheduler.run_tick(force_action="experiment")
        scheduler.run_tick(force_action="rest")  # avoid the repeat rule
    availability = {a["name"]: a for a in scheduler.action_availability()}
    for name in ("experiment", "develop"):
        assert availability[name]["artist_may_choose"] is False
        assert "waiting for a critique" in availability[name]["nudge"]
    assert availability["critique"]["artist_may_choose"] is True


def test_unstudied_images_block_more_seeking(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    for i in range(3):
        image = studio_root / "data" / "sources" / f"s{i}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(image)
        scheduler.db.add_source("local", str(i), f"S{i}", None, "file://x", "local", f"data/sources/s{i}.png")
    seek = next(a for a in scheduler.action_availability() if a["name"] == "seek_inspiration")
    assert seek["artist_may_choose"] is False and "studied" in seek["nudge"]


def test_behaviour_rules_can_be_turned_off(studio_root: Path) -> None:
    set_behaviour(studio_root, **ALL_RULES_OFF)
    scheduler = make_scheduler(studio_root, ScriptedLLM({"decision": fixed_decision("reflect")}))
    for _ in range(4):
        scheduler.run_tick()
    assert [e["action"] for e in scheduler.db.last_events(4)] == ["reflect"] * 4
    assert scheduler.db.get_state()["mood"] == "curious"


# ---------- boredom ----------
def test_boredom_levels_follow_the_documented_curve() -> None:
    from studio.boredom import boredom_levels

    def level(history: list[str]) -> float:
        return boredom_levels(history, 0.85, 10).levels.get("research", 0.0)

    limit = 0.45
    assert level(["research"]) == pytest.approx(0.19, abs=0.01)
    assert level(["research"] * 2) == pytest.approx(0.35, abs=0.01) and level(["research"] * 2) < limit
    assert level(["research"] * 3) == pytest.approx(0.48, abs=0.01) and level(["research"] * 3) > limit
    # Alternating, seen when choosing (the other action was last): still caught.
    assert level(["research", "critique"] * 5) == pytest.approx(0.46, abs=0.01) and level(["research", "critique"] * 5) > limit
    assert level(["research", "a", "b"] * 4) == pytest.approx(0.27, abs=0.01) and level(["research", "a", "b"] * 4) < limit
    assert level(["research"] + ["experiment"] * 12) == 0.0  # outside the window
    assert boredom_levels(["research"], 0, 10).levels == {}


def test_alternating_repetition_is_caught_by_boredom(studio_root: Path) -> None:
    """The repeat rule misses research-rest-research-rest; boredom does not."""
    set_behaviour(studio_root, max_unreviewed_drafts=0)
    scheduler = make_scheduler(studio_root)
    for _ in range(5):
        scheduler.db.set_state("energy", "100")  # isolate boredom from tiredness
        scheduler.run_tick(force_action="experiment")
        scheduler.run_tick(force_action="critique")
    experiment = next(a for a in scheduler.action_availability() if a["name"] == "experiment")
    assert experiment["artist_may_choose"] is False
    assert "bored of experiment" in experiment["nudge"]
    assert scheduler.db.get_state()["mood"].startswith("restless (bored of")
    decision = scheduler._decision_context(scheduler.allowed_actions())
    assert decision["boredom"]["experiment"] >= 0.45
    assert "Repetition makes you bored" in decision["system_prompt"]


def test_boredom_costs_energy_and_fresh_actions_restore_it(studio_root: Path) -> None:
    set_behaviour(studio_root, max_unreviewed_drafts=0, max_repeats=0)
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    first = last_event(scheduler)["result"]["boredom"]
    assert first == {"level": 0.0, "energy_change": 2.0}  # fresh: a bonus
    scheduler.run_tick(force_action="experiment")
    second = last_event(scheduler)["result"]["boredom"]
    assert second["level"] == pytest.approx(0.187, abs=0.01)
    assert second["energy_change"] == pytest.approx(-0.187 * 10, abs=0.1)
    scheduler.run_tick(force_action="experiment")
    third = last_event(scheduler)["result"]["boredom"]
    assert third["energy_change"] < second["energy_change"] < 0  # it keeps getting worse


# ---------- reflection ----------
def test_reflection_waits_until_something_new_happened(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="reflect")
    reflect = next(a for a in scheduler.action_availability() if a["name"] == "reflect")
    assert reflect["artist_may_choose"] is False and "since the last reflection" in reflect["nudge"]
    for _ in range(3):
        scheduler.run_tick(force_action="experiment")
        scheduler.run_tick(force_action="rest")  # rest does not count as news
    reflect = next(a for a in scheduler.action_availability() if a["name"] == "reflect")
    assert reflect["artist_may_choose"] is True


def test_reflection_gets_what_changed_not_its_own_echo(studio_root: Path) -> None:
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="reflect")
    scheduler.run_tick(force_action="experiment")

    scheduler.run_tick(force_action="reflect")

    request = [r for r in llm.requests if r.get("task") == "reflection"][-1]
    data = json.loads(request["user_prompt"])
    assert [e["action"] for e in data["new_since_last_reflection"]] == ["experiment"]
    # Its previous reflection is not shown: a small model copies it word for word.
    assert "Lately:" not in request["user_prompt"]
    stored = {m["text"] for m in scheduler.db.all_memories() if m["metadata"].get("source") in {"reflection", "statement"}}
    assert not stored & set(data["related_memories"])  # its own words are not fed back
    result = last_event(scheduler)["result"]
    assert result["data"]["learned"] and result["data"]["next_intention"]
    # The stub repeats its statement; an unchanged statement is not saved again.
    assert result["data"]["statement_kept_because_unchanged"] is True
    kinds = [e["kind"] for e in scheduler.db.last_diary_entries(10)]
    assert kinds.count("statement") == 1


def test_a_reflection_that_repeats_itself_is_discarded(studio_root: Path) -> None:
    same = json.dumps({"reflection": "I keep exploring formless composition and visual rhythm."})
    llm = ScriptedLLM({"reflection": same})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="reflect")
    scheduler.run_tick(force_action="experiment")

    scheduler.run_tick(force_action="reflect")

    event = last_event(scheduler)
    assert event["status"] == "skipped"
    retry = [r for r in llm.requests if r.get("task") == "reflection"][-1]
    assert "repeated the previous one" in retry["user_prompt"]
    assert [e["kind"] for e in scheduler.db.last_diary_entries(10)].count("reflection") == 1


# ---------- research ----------
class FakeWikipediaHTTP:
    """Wikipedia search returning fixed pages, recording each summary fetch."""

    def __init__(self, pages: list[tuple[int, str]]):
        self.pages = pages
        self.fetched: list[str] = []

    def get_json(self, url: str) -> dict[str, Any]:
        if "/search/page" in url:
            return {"pages": [{"id": pid, "title": title} for pid, title in self.pages]}
        from urllib.parse import unquote

        title = unquote(url.rsplit("/", 1)[-1]).replace("_", " ")
        self.fetched.append(title)
        return {"extract": f"About {title}.", "content_urls": {}}


def research_scheduler(root: Path, pages: list[tuple[int, str]]):
    from studio.sources.wikipedia import WikipediaClient

    llm = ScriptedLLM()
    scheduler = make_scheduler(root, llm)
    http = FakeWikipediaHTTP(pages)
    scheduler.wikipedia_client = WikipediaClient(http)
    return scheduler, http, llm


def test_research_skips_pages_it_already_knows(studio_root: Path) -> None:
    scheduler, http, _ = research_scheduler(studio_root, [(1, "Realism"), (2, "Realist painting")])
    # Different topics whose searches return the same pages.
    scheduler.run_tick(force_action="research", action_params={"query": "realism"})
    scheduler.run_tick(force_action="research", action_params={"query": "realist painters"})
    assert http.fetched == ["Realism", "Realist painting"]

    scheduler.run_tick(force_action="research", action_params={"query": "verism"})

    event = last_event(scheduler)
    assert event["status"] == "skipped"
    assert "a page I already read" in event["result"]["summary"]
    assert len(http.fetched) == 2  # nothing fetched or saved again
    assert len(scheduler.db.research_sources()) == 2


def test_research_follows_up_its_own_next_topic(studio_root: Path) -> None:
    from studio.actions.research import read_research_queue

    scheduler, _, llm = research_scheduler(studio_root, [(1, "Sfumato"), (2, "Colour harmony")])
    scheduler.run_tick(force_action="research", action_params={"query": "sfumato"})
    assert read_research_queue(scheduler.db) == ["colour harmony"]
    result = last_event(scheduler)["result"]["data"]
    assert result["takeaway"] and result["next_topic_queued"] == "colour harmony"
    request = [r for r in llm.requests if r.get("task") == "research"][-1]
    assert "already_researched" in request["user_prompt"]

    scheduler.run_tick(force_action="research")  # no query: follow up the queue

    assert last_event(scheduler)["result"]["data"]["query"] == "colour harmony"
    assert read_research_queue(scheduler.db) == []  # stub suggests it again: not re-queued
    context = scheduler._decision_context(scheduler.allowed_actions())
    assert context["research_already_done"] == ["Colour harmony", "Sfumato"]


def test_long_research_sentences_fall_back_to_a_queued_topic(studio_root: Path) -> None:
    from studio.actions.params import ResearchParams, parse_params

    with pytest.raises(Exception):
        parse_params(ResearchParams, {"query": "New art concepts and visual techniques that can enhance 'Formless Composition' further"})
    assert parse_params(ResearchParams, {"topic": "sfumato"}) == {"query": "sfumato"}


# ---------- memory ----------
def test_near_duplicate_memories_are_not_stored_twice(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    memory = scheduler._get_memory()
    memory.add("History of the nude in art reflects the evolution of artistic expression.")
    memory.add("History of the nude in art: reflects the evolution of artistic expression!")
    memory.add("Sfumato softens edges with gradual tonal transitions.")
    assert len(scheduler.db.all_memories()) == 2


class _VisionReply:
    def __init__(self, content: str):
        self._body = json.dumps({"message": {"content": content}}).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def _vision_image(tmp_path):
    from PIL import Image

    path = tmp_path / "draft.png"
    Image.new("RGB", (8, 8), "navy").save(path)
    return path


def test_ollama_vision_caps_every_field_so_json_closes(tmp_path):
    from unittest.mock import patch

    from studio.backends.vision import OLLAMA_FIELD_MAX_CHARS, OllamaVision

    good = json.dumps({key: "fine" for key in (
        "composition", "palette", "technique", "mood", "what_i_could_learn")})
    vision = OllamaVision("http://localhost:11434", "moondream", 5, 10_000, 512)
    with patch("studio.backends.vision.urllib.request.urlopen",
               return_value=_VisionReply(good)) as urlopen:
        vision.analyze(_vision_image(tmp_path), {"title": "t"})
    schema = json.loads(urlopen.call_args.args[0].data)["format"]
    assert all(
        field["maxLength"] == OLLAMA_FIELD_MAX_CHARS for field in schema["properties"].values()
    )


def test_ollama_vision_retries_once_after_a_cut_off_reply(tmp_path):
    from unittest.mock import patch

    import pytest

    from studio.backends.vision import InvalidVisionReply, OllamaVision

    good = json.dumps({key: "fine" for key in (
        "composition", "palette", "technique", "mood", "what_i_could_learn")})
    truncated = '{"composition": "Branch Hill Pond with a long ramb'
    vision = OllamaVision("http://localhost:11434", "moondream", 5, 10_000, 512)
    image = _vision_image(tmp_path)
    with patch("studio.backends.vision.urllib.request.urlopen",
               side_effect=[_VisionReply(truncated), _VisionReply(good)]) as urlopen:
        notes = vision.analyze(image, {"title": "t"})
    assert notes.mood == "fine" and urlopen.call_count == 2

    with patch("studio.backends.vision.urllib.request.urlopen",
               side_effect=[_VisionReply(truncated), _VisionReply(truncated)]):
        with pytest.raises(InvalidVisionReply):
            vision.analyze(image, {"title": "t"})


# ---------- research picks a relevant page ----------
LIVE_RESULTS = [  # what Wikipedia really returned for "Artistic collaboration"
    (11538573, "Rosie Huntington-Whiteley", "British model (born 1987)"),
    (303330, "Collaboration", "Act of working together"),
    (1219947, "Sally Taylor (musician)", "American singer-songwriter (born 1974)"),
]


class DescribedWikipediaHTTP(FakeWikipediaHTTP):
    def __init__(self, pages):
        super().__init__([(pid, title) for pid, title, _ in pages])
        self.descriptions = {pid: d for pid, _, d in pages}

    def get_json(self, url: str) -> dict[str, Any]:
        result = super().get_json(url)
        for page in result.get("pages", []):
            page["description"] = self.descriptions[page["id"]]
        return result


def described_scheduler(root: Path, pick):
    from studio.sources.wikipedia import WikipediaClient

    llm = ScriptedLLM({"research_pick": pick})
    scheduler = make_scheduler(root, llm)
    http = DescribedWikipediaHTTP(LIVE_RESULTS)
    scheduler.wikipedia_client = WikipediaClient(http)
    return scheduler, http, llm


def test_the_artist_picks_the_page_that_is_about_the_topic(studio_root: Path) -> None:
    pick = json.dumps({"index": 1, "why": "Collaboration is the actual concept."})
    scheduler, http, llm = described_scheduler(studio_root, pick)

    scheduler.run_tick(force_action="research", action_params={"query": "Artistic collaboration"})

    assert http.fetched == ["Collaboration"]
    request = next(r for r in llm.requests if r.get("task") == "research_pick")
    listing = json.loads(request["user_prompt"])["results"]
    assert listing[0]["description"] == "British model (born 1987)"
    assert request["response_schema"]["properties"]["index"]["enum"] == [-1, 0, 1, 2]
    assert last_event(scheduler)["result"]["data"]["why_this_page"]


def test_an_off_topic_pick_is_refused(studio_root: Path) -> None:
    pick = json.dumps({"index": 0, "why": "Famous."})  # the model picked the fashion model
    scheduler, http, _ = described_scheduler(studio_root, pick)

    scheduler.run_tick(force_action="research", action_params={"query": "Artistic collaboration"})

    event = last_event(scheduler)
    assert event["status"] == "skipped"
    assert "does not mention the topic" in event["result"]["summary"]
    assert http.fetched == [] and scheduler.db.research_sources() == []


def test_no_relevant_page_means_no_research_is_saved(studio_root: Path) -> None:
    pick = json.dumps({"index": -1, "why": "These are companies and games, not art."})
    scheduler, http, _ = described_scheduler(studio_root, pick)

    scheduler.run_tick(force_action="research", action_params={"query": "Visual rhythm"})

    event = last_event(scheduler)
    assert event["status"] == "skipped" and "no relevant page" in event["result"]["summary"]
    assert http.fetched == [] and scheduler.db.all_memories() == []


# ---------- model-chosen artwork IDs and lost connections ----------
def test_a_stale_artwork_id_from_the_model_falls_back_to_the_waiting_work(studio_root: Path) -> None:
    set_behaviour(studio_root, **ALL_RULES_OFF)
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="critique")
    scheduler.run_tick(force_action="experiment")  # artwork 2 now waits for critique
    llm.overrides["decision"] = lambda _ctx: json.dumps(
        {"action": "critique", "reasoning": "Again.", "params": {"artwork_id": 1},
         "expected_next": None}
    )

    scheduler.run_tick()  # the model names artwork 1, which is already critiqued

    event = last_event(scheduler)
    assert event["status"] == "ok", event["error"]
    assert event["result"]["data"]["artwork_id"] == 2
    decision = next(r for r in llm.requests if r.get("task", "decision") == "decision")
    assert "artworks_waiting" in decision


def test_an_artwork_id_you_choose_yourself_stays_strict(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="critique")
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="critique", action_params={"artwork_id": 1})
    event = last_event(scheduler)
    assert event["status"] == "error" and "not eligible" in event["error"]


def test_lost_connection_raises_network_unavailable() -> None:
    import urllib.error
    from unittest.mock import patch

    from studio.sources.http import NetworkUnavailableError

    client = PublicAPIClient(user_agent="test/1.0", timeout_seconds=1, retries=0)
    with patch("studio.sources.http.urllib.request.urlopen",
               side_effect=urllib.error.URLError("[Errno 11001] getaddrinfo failed")):
        with pytest.raises(NetworkUnavailableError, match="is the internet down"):
            client.get_json("https://en.wikipedia.org/w/rest.php/v1/search/page?q=x")


def _log_research(scheduler: Scheduler, error: str | None, minutes_ago: float) -> None:
    from datetime import datetime, timedelta, timezone

    tick = scheduler.db.create_tick("test")
    scheduler.db.add_event(tick, "research", {}, {"summary": "x"},
                           "error" if error else "ok", error, 0.0)
    ts = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()
    with scheduler.db.connect() as connection:
        connection.execute("UPDATE events SET ts = ? WHERE id = (SELECT MAX(id) FROM events)", (ts,))


def test_after_a_lost_connection_the_artist_works_offline_for_a_while(studio_root: Path) -> None:
    set_behaviour(studio_root, **ALL_RULES_OFF)  # only the offline rule stays on
    scheduler = make_scheduler(studio_root)
    offline = "Traceback...\nstudio.sources.http.NetworkUnavailableError: Could not reach x"
    _log_research(scheduler, offline, minutes_ago=3)
    nudges = {a["name"]: a["nudge"] for a in scheduler.action_availability()}
    assert "internet seemed to be down" in nudges["research"]
    assert "internet seemed to be down" in nudges["seek_inspiration"]
    assert nudges["experiment"] is None

    _log_research(scheduler, offline, minutes_ago=20)  # long enough ago: try again
    assert next(a for a in scheduler.action_availability() if a["name"] == "research")["nudge"] is None

    _log_research(scheduler, "ValueError: something else", minutes_ago=1)  # not a connection problem
    assert next(a for a in scheduler.action_availability() if a["name"] == "research")["nudge"] is None


REAL_STATEMENT = (
    "The studio is currently exploring ways to enhance the artistic statement of 'Formless "
    "Composition' through the integration of more defined artistic concepts, expanded color "
    "palettes, and refined visual rhythm to create a more compelling and coherent piece."
)


def test_the_real_repeated_reflection_is_caught(studio_root: Path) -> None:
    """Ticks 96/100/110 in the real studio: the statement pasted in, plus a Learned line."""
    copy = json.dumps({
        "reflection": REAL_STATEMENT,
        "learned": ["The importance of movement and dynamic composition in art."],
    })
    llm = ScriptedLLM({"reflection": copy})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.diary.add("statement", REAL_STATEMENT)
    scheduler.run_tick(force_action="experiment")

    scheduler.run_tick(force_action="reflect")

    event = last_event(scheduler)
    assert event["status"] == "skipped"
    retry = [r for r in llm.requests if r.get("task") == "reflection"][-1]
    assert "only restated current_statement" in retry["user_prompt"]


def test_failed_actions_do_not_count_as_news_for_reflection(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="reflect")
    for _ in range(4):
        tick = scheduler.db.create_tick("test")
        scheduler.db.add_event(tick, "seek_inspiration", {}, {"summary": "failed"}, "error", "x", 0.0)
    reflect = next(a for a in scheduler.action_availability() if a["name"] == "reflect")
    assert reflect["artist_may_choose"] is False
    assert "only 0 new thing" in reflect["nudge"]


def test_research_refuses_a_topic_it_already_covered(studio_root: Path) -> None:
    scheduler, http, llm = research_scheduler(studio_root, [(1, "Realism"), (2, "Colour harmony")])
    scheduler.run_tick(force_action="research", action_params={"query": "Realism"})
    scheduler.db.set_state("research_queue", "[]")  # nothing queued to switch to

    for repeat in ("Realism in modern art", "realism in art", "Realism"):
        scheduler.run_tick(force_action="research", action_params={"query": repeat})
        event = last_event(scheduler)
        assert event["status"] == "skipped", repeat
        assert "covered by 'Realism'" in event["result"]["summary"]
        assert "never looked into" in event["result"]["summary"]
    assert http.fetched == ["Realism"]
    # A covered topic is never searched again; only fresh topics are.
    picked_topics = [
        json.loads(r["user_prompt"])["topic"]
        for r in llm.requests
        if r.get("task") == "research_pick"
    ]
    assert picked_topics[0] == "Realism"
    assert not any("realism" in topic.casefold() for topic in picked_topics[1:])


def test_research_on_a_covered_topic_moves_on_to_a_fresh_one(studio_root: Path) -> None:
    scheduler, http, _ = research_scheduler(
        studio_root, [(1, "Neural network"), (2, "Complementary colors")]
    )
    scheduler.run_tick(force_action="research", action_params={"query": "Neural networks"})
    scheduler.db.set_state("research_queue", "[]")

    # The model keeps asking for the same thing.
    scheduler.run_tick(force_action="research", action_params={"query": "Neural networks in art"})

    event = last_event(scheduler)
    assert event["status"] == "ok", event["result"]
    data = event["result"]["data"]
    assert data["switched_from_covered_topic"] == "Neural networks in art"
    assert data["title"] == "Complementary colors"
    assert "Neural networks in art" in data["topics_tried"]
    assert http.fetched == ["Neural network", "Complementary colors"]


def test_topics_passed_over_are_not_offered_again(studio_root: Path) -> None:
    from studio.actions.research import STARTER_TOPICS, fresh_topics

    scheduler, _, _ = research_scheduler(studio_root, [(1, "Realism")])
    offered = fresh_topics(scheduler.db, limit=3)
    assert offered == list(STARTER_TOPICS[:3])
    scheduler.run_tick(force_action="research", action_params={"query": "Realism"})
    scheduler.run_tick(force_action="research", action_params={"query": "Realism"})
    tried = last_event(scheduler)["result"]["data"]["topics_tried"]
    assert tried and not set(tried) & set(fresh_topics(scheduler.db, limit=10))


def test_fresh_topics_include_artists_the_studio_collected(studio_root: Path) -> None:
    from studio.actions.research import fresh_topics

    db = Database(studio_root / "data" / "studio.db")
    db.initialize()
    db.add_source(
        provider="cma", source_id="1", title="Composition", artist="Piet Mondrian (Dutch, 1872–1944)",
        url="https://clevelandart.org/art/1", license_name="CC0", local_path="data/sources/x.jpg",
    )
    assert "Piet Mondrian" in fresh_topics(db, limit=4)


def test_topic_similarity_ignores_generic_art_words() -> None:
    from studio.actions.research import covered_by

    known = ["Realism", "Light in painting", "Formless Composition", "Painting"]
    assert covered_by("Realism in modern art", known) == "Realism"
    assert covered_by("light and shadow in painting", known) == "Light in painting"
    assert covered_by("Formless Composition art movement", known) == "Formless Composition"
    for new_topic in ("Sfumato", "Impressionism", "Oil painting", "Colour harmony"):
        assert covered_by(new_topic, known) is None, new_topic


# ---------- improvement requests ----------
def asking_reflection(**fields):
    def reply(ctx):
        data = json.loads(ctx["user_prompt"].split("\n")[0])
        latest = (data["new_since_last_reflection"] or [{"summary": "quiet"}])[-1]["summary"]
        return json.dumps({
            "reflection": f"After {latest} I tried to paint glowing light.",
            "learned": [f"{latest} taught me about light"],
            **fields,
        })
    return reply


GRADIENTS = {"missing_ability": "textures", "missing_detail": "I wanted soft glowing light."}


def test_reflection_asks_for_an_ability_from_the_menu(studio_root: Path) -> None:
    llm = ScriptedLLM({"reflection": asking_reflection(**GRADIENTS)})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")

    scheduler.run_tick(force_action="reflect")

    [request] = scheduler.db.list_requests()
    assert request["kind"] == "ability"
    assert request["ask"] == "Let me paint with textures (paper, canvas, noise, hatching)"
    assert "soft glowing light" in request["why"]
    assert request["status"] == "open" and request["source"] == "reflection"
    [filed] = last_event(scheduler)["result"]["data"]["improvement_request"]
    assert filed["result"] == "new request"
    prompt = json.loads([r for r in llm.requests if r.get("task") == "reflection"][-1]["user_prompt"])
    assert "brush strokes" in prompt["my_abilities"]


def test_the_same_need_is_counted_not_asked_again(studio_root: Path) -> None:
    llm = ScriptedLLM({"reflection": asking_reflection(**GRADIENTS)})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")
    llm.overrides["reflection"] = asking_reflection(
        missing_ability="textures", missing_detail="A sunset needs a smooth sky."
    )
    scheduler.run_tick(force_action="critique")
    scheduler.run_tick(force_action="reflect")

    [request] = scheduler.db.list_requests()
    assert request["times_felt"] == 2 and "sunset" in request["why"]


def test_your_answer_reaches_the_artist_and_is_not_asked_again(studio_root: Path) -> None:
    llm = ScriptedLLM({"reflection": asking_reflection(**GRADIENTS)})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")
    [request] = scheduler.db.list_requests()
    scheduler.db.answer_request(request["id"], "declined", "Not yet: try layering shapes.")

    scheduler.run_tick(force_action="critique")
    scheduler.run_tick(force_action="reflect")

    prompt = json.loads([r for r in llm.requests if r.get("task") == "reflection"][-1]["user_prompt"].split("\n")[0])
    [seen] = prompt["my_requests_to_caretaker"]
    assert seen["status"] == "declined" and seen["your_caretakers_reply"].startswith("Not yet")
    [filed] = last_event(scheduler)["result"]["data"]["improvement_request"]
    assert filed["result"] == "already declined"
    assert len(scheduler.db.list_requests()) == 1


@pytest.mark.parametrize(
    "advice",
    [
        "Improve your ability to apply tone and shading in etching.",
        "Practise creating more complex colour scales with notan values.",
        "I need to improve my ability to critique my work effectively.",
        "What improvement would allow me to better apply composition?",
        "Use a vision model to analyze the color harmony.",
    ],
)
def test_advice_to_itself_is_not_a_request(studio_root: Path, advice: str) -> None:
    """Live run: every one of these was filed as a 'request' by qwen3 1.7b."""
    llm = ScriptedLLM({"reflection": asking_reflection(other_request=advice, question_for_caretaker=advice)})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")
    assert last_event(scheduler)["status"] == "ok"
    assert scheduler.db.list_requests() == []


def test_a_real_other_request_is_kept(studio_root: Path) -> None:
    llm = ScriptedLLM({"reflection": asking_reflection(other_request="Give me a way to repeat a shape as a pattern.")})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")
    [request] = scheduler.db.list_requests()
    assert request["kind"] == "ability" and request["ask"].startswith("Give me a way")


def test_the_artist_can_ask_your_opinion_on_an_artwork(studio_root: Path) -> None:
    llm = ScriptedLLM({"reflection": asking_reflection(
        question_for_caretaker="Does the red band make this sketch feel too heavy?",
        about_artwork_id=1,
    )})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")

    [request] = scheduler.db.list_requests()
    assert request["kind"] == "opinion" and request["artwork_id"] == 1
    prompt = json.loads([r for r in llm.requests if r.get("task") == "reflection"][-1]["user_prompt"].split("\n")[0])
    assert prompt["my_recent_artworks"][0]["id"] == 1

    scheduler.db.answer_request(request["id"], "done", "A little. Try a thinner band.")
    scheduler.run_tick(force_action="critique")
    scheduler.run_tick(force_action="reflect")
    prompt = json.loads([r for r in llm.requests if r.get("task") == "reflection"][-1]["user_prompt"].split("\n")[0])
    [seen] = prompt["my_requests_to_caretaker"]
    assert seen["kind"] == "opinion" and seen["your_caretakers_reply"] == "A little. Try a thinner band."


def test_an_opinion_about_a_missing_artwork_drops_the_id(studio_root: Path) -> None:
    llm = ScriptedLLM({"reflection": asking_reflection(
        question_for_caretaker="Which of my sketches do you like best?", about_artwork_id=99,
    )})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")
    [request] = scheduler.db.list_requests()
    assert request["kind"] == "opinion" and request["artwork_id"] is None


def test_research_beyond_the_artists_tools_files_a_request(studio_root: Path) -> None:
    scheduler, _, llm = research_scheduler(studio_root, [(1, "Sfumato")])
    stub = StubLLM()

    def research_reply(ctx):
        data = json.loads(stub.generate(ctx))
        return json.dumps({**data, "can_apply_with_my_abilities": "no",
                           "missing_ability": "textures",
                           "missing_detail": "Sfumato needs soft blended edges."})

    llm.overrides["research"] = research_reply
    scheduler.run_tick(force_action="research", action_params={"query": "sfumato"})

    [request] = scheduler.db.list_requests()
    assert request["source"] == "research" and "Sfumato" in request["why"]
    assert request["ask"] == "Let me paint with textures (paper, canvas, noise, hatching)"


def test_a_missing_ability_is_ignored_when_the_artist_says_it_can_apply_it(studio_root: Path) -> None:
    scheduler, _, llm = research_scheduler(studio_root, [(1, "Sfumato")])
    stub = StubLLM()
    llm.overrides["research"] = lambda ctx: json.dumps({
        **json.loads(stub.generate(ctx)), "can_apply_with_my_abilities": "yes",
        "missing_ability": "textures",
    })
    scheduler.run_tick(force_action="research", action_params={"query": "sfumato"})
    assert scheduler.db.list_requests() == []


def test_more_books_names_the_subject_and_unknown_items_are_ignored(studio_root: Path) -> None:
    from studio.improvement_requests import request_ability

    db = make_scheduler(studio_root).db
    filed = request_ability(db, "more_books", "Islamic geometric patterns", "While reading", "reading")
    assert filed["result"] == "new request"
    assert db.list_requests()[0]["ask"] == "Add more books to my library about Islamic geometric patterns"
    assert request_ability(db, "a jetpack", "fly", "While reading", "reading") is None
    assert request_ability(db, "none", "", "While reading", "reading") is None


def test_requests_are_not_an_action_the_artist_can_pick(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    names = {a["name"] for a in scheduler.action_availability()}
    assert not any("request" in name for name in names)


def test_answering_a_request_validates_the_status(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    request_id = scheduler.db.add_request("More colours", "", "reflection")
    with pytest.raises(ValueError):
        scheduler.db.answer_request(request_id, "maybe")
    with pytest.raises(ValueError):
        scheduler.db.answer_request(999, "approved")


# ---------- frustration and dead ends (from a live run) ----------
def test_fruitless_attempts_bore_the_artist_twice_as_fast() -> None:
    from studio.boredom import boredom_levels

    plain = boredom_levels([("research", 1.0), ("critique", 1.0)] * 2, 0.85, 10).of("research")
    fruitless = boredom_levels([("research", 2.0), ("critique", 1.0)] * 2, 0.85, 10).of("research")
    assert fruitless == pytest.approx(2 * plain, abs=0.01)
    assert boredom_levels([("research", 2.0)] * 10, 0.85, 10).of("research") == 1.0  # capped


def test_research_dead_ends_are_blocked_quickly(studio_root: Path) -> None:
    """Live run: 'Neural networks in art' found nothing 15 times, just under the limit."""
    set_behaviour(studio_root, max_repeats=0)
    scheduler, _, llm = research_scheduler(studio_root, [(1, "Neural network (machine learning)")])
    llm.overrides["research_pick"] = json.dumps({"index": -1, "why": "Not about art."})
    scheduler.run_tick(force_action="research", action_params={"query": "Neural networks in art"})
    scheduler.run_tick(force_action="critique")  # nothing to critique: refused, not counted
    scheduler.run_tick(force_action="rest")
    scheduler.run_tick(force_action="research", action_params={"query": "Generative art"})

    research = next(a for a in scheduler.action_availability() if a["name"] == "research")
    assert research["artist_may_choose"] is False and "bored of research" in research["nudge"]
    context = scheduler._decision_context(scheduler.allowed_actions())
    assert "Neural networks in art" in context["research_topics_already_tried"]


def test_a_covered_topic_redirects_to_a_queued_curiosity(studio_root: Path) -> None:
    from studio.actions.research import read_research_queue

    scheduler, http, _ = research_scheduler(studio_root, [(1, "Realism"), (2, "Colour harmony")])
    scheduler.run_tick(force_action="research", action_params={"query": "Realism"})
    assert read_research_queue(scheduler.db) == ["colour harmony"]

    scheduler.run_tick(force_action="research", action_params={"query": "Realism in art"})

    event = last_event(scheduler)
    assert event["status"] == "ok"
    assert event["result"]["data"]["switched_from_covered_topic"] == "Realism in art"
    assert event["result"]["data"]["query"] == "colour harmony"
    assert http.fetched == ["Realism", "Colour harmony"]
    assert read_research_queue(scheduler.db) == []


def test_being_rate_limited_also_pauses_online_actions(studio_root: Path) -> None:
    set_behaviour(studio_root, **ALL_RULES_OFF)
    scheduler = make_scheduler(studio_root)
    _log_research(scheduler, "SourceRequestError: Source returned HTTP 429 for https://x", minutes_ago=2)
    research = next(a for a in scheduler.action_availability() if a["name"] == "research")
    assert "slow down" in research["nudge"]


def test_caretaker_fields_are_required_so_a_small_model_decides(studio_root: Path) -> None:
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="reflect")
    schema = [r for r in llm.requests if r.get("task") == "reflection"][-1]["response_schema"]
    assert {"missing_ability", "question_for_caretaker"} <= set(schema["required"])


def test_only_one_opinion_question_is_open_at_a_time(studio_root: Path) -> None:
    from studio.improvement_requests import ask_opinion

    db = make_scheduler(studio_root).db
    first = ask_opinion(db, "Is my palette too muted lately?", None, "reflection")
    second = ask_opinion(db, "Should I try larger shapes next?", None, "reflection")
    assert first["result"] == "new request"
    assert second == {"request_id": first["request_id"], "result": "still waiting for an answer"}
    db.answer_request(first["request_id"], "done", "A little.")
    assert ask_opinion(db, "Should I try larger shapes next?", None, "reflection")["result"] == "new request"


def test_an_opinion_naming_a_work_by_title_is_linked_to_it(studio_root: Path) -> None:
    from studio.improvement_requests import ask_opinion

    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    artwork = scheduler.db.list_artworks(limit=1)[0]
    title = artwork["params"]["plan"]["title"]
    filed = ask_opinion(scheduler.db, f"What do you think of the rhythm in '{title}'?", None, "reflection")
    assert scheduler.db.get_request(filed["request_id"])["artwork_id"] == artwork["id"]

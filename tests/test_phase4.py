"""Acceptance tests for critique, decision, publishing, and the gallery."""

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
from conftest import write_offline_config

from studio.actions.critique import novelty_score
from studio.backends.llm import StubLLM
from studio.cli import main
from studio.config import load_config
from studio.db import Database
from studio.scheduler import Scheduler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFLINE_ACTIONS = {"experiment", "develop", "critique", "decide", "publish", "reflect", "rest"}


@pytest.fixture
def studio_root(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    write_offline_config(config_path)
    return tmp_path


def edit_config(studio_root: Path, old: str, new: str) -> None:
    path = studio_root / "config.yaml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def make_scheduler(studio_root: Path, llm=None) -> Scheduler:
    config, _ = load_config(studio_root / "config.yaml")
    scheduler = Scheduler(
        config,
        studio_root,
        db=Database(studio_root / "data" / "studio.db"),
        llm=llm,
    )
    scheduler.initialize()
    return scheduler


class ScriptedLLM:
    """Stub LLM with per-task overrides; records every request it receives."""

    def __init__(self, overrides: dict[str, Any] | None = None):
        self.stub = StubLLM(seed=1)
        self.overrides = overrides or {}
        self.requests: list[dict[str, Any]] = []

    def generate(self, context: dict[str, Any]) -> str:
        self.requests.append(context)
        task = context.get("task", "decision")
        override = self.overrides.get(task)
        if override is None:
            return self.stub.generate(context)
        return override(context) if callable(override) else override


def rest_decision(_context: dict[str, Any]) -> str:
    return json.dumps(
        {"action": "rest", "reasoning": "Resting.", "params": {}, "expected_next": None}
    )


def last_event(scheduler: Scheduler) -> dict[str, Any]:
    return scheduler.db.last_events(1)[0]


def experiment(scheduler: Scheduler) -> int:
    scheduler.run_tick(force_action="experiment")
    event = last_event(scheduler)
    assert event["status"] == "ok", event["error"]
    return event["result"]["data"]["artwork_id"]


def forced(scheduler: Scheduler, action: str, artwork_id: int | None = None) -> dict[str, Any]:
    params = {"artwork_id": artwork_id} if artwork_id is not None else None
    scheduler.run_tick(force_action=action, action_params=params)
    return last_event(scheduler)


def test_critique_writes_rubric_scores_novelty_and_memory(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    artwork_id = experiment(scheduler)

    event = forced(scheduler, "critique")

    assert event["status"] == "ok", event["error"]
    critique = scheduler.db.get_artwork(artwork_id)["critique"]
    assert set(critique["scores"]) == {
        "composition", "color", "originality", "coherence", "technical_quality"
    }
    assert all(1 <= value <= 10 for value in critique["scores"].values())
    assert critique["novelty"] == 1.0
    assert critique["nearest_artwork_id"] is None
    assert critique["overall"] == pytest.approx(sum(critique["scores"].values()) / 5)
    assert any("Critique of" in item["text"] for item in scheduler.db.all_memories())
    # Nothing is left to critique, so critique is no longer allowed.
    assert forced(scheduler, "critique")["status"] == "error"
    assert "critique" not in last_event(scheduler)["result"]["allowed_actions"]


def test_novelty_drops_when_a_near_duplicate_is_added(studio_root: Path, monkeypatch) -> None:
    import studio.actions.experiment as experiment_module

    # Experiments normally refuse near-duplicates; switch that off to test critique.
    monkeypatch.setattr(experiment_module, "MIN_SKETCH_NOVELTY", 0.0)
    monkeypatch.setattr(experiment_module, "MIN_LAST_TRY_NOVELTY", 0.0)
    scheduler = make_scheduler(studio_root)
    first = experiment(scheduler)
    plan = scheduler.db.get_artwork(first)["params"]["plan"]
    duplicate = json.dumps({**plan, "title": "The Same Again"})
    monkeypatch.setattr(experiment_module, "pick_canvas_colour", lambda db: plan["background"])
    scheduler.llm = scheduler.decision.backend = ScriptedPlanLLM(duplicate)
    second = experiment(scheduler)

    forced(scheduler, "critique", first)
    forced(scheduler, "critique", second)

    first_critique = scheduler.db.get_artwork(first)["critique"]
    second_critique = scheduler.db.get_artwork(second)["critique"]
    assert first_critique["novelty"] == 1.0
    assert second_critique["novelty"] < 0.05
    assert second_critique["nearest_artwork_id"] == first
    assert second_critique["scores"]["originality"] < first_critique["scores"]["originality"]


def test_the_last_try_accepts_a_sketch_only_slightly_too_close(studio_root: Path, monkeypatch) -> None:
    """Live loop: 7 experiments in a row were lost on a last try with novelty 0.20-0.28."""
    import studio.actions.experiment as experiment_module

    scheduler = make_scheduler(studio_root)
    experiment(scheduler)
    nearest = scheduler.db.list_artworks(limit=1)[0]
    for novelty, status in ((0.25, "ok"), (0.1, "error")):
        monkeypatch.setattr(experiment_module, "plan_novelty", lambda plan, ctx, n=novelty: (n, nearest))
        scheduler.db.set_state("energy", "100")
        scheduler.run_tick(force_action="experiment")
        assert last_event(scheduler)["status"] == status


def test_assigned_canvas_colour_lets_a_repetitive_model_make_new_work(studio_root: Path) -> None:
    from studio.originality import _hex_to_rgb

    scheduler = make_scheduler(studio_root)
    first = experiment(scheduler)
    plan = scheduler.db.get_artwork(first)["params"]["plan"]
    backgrounds = [plan["background"]]
    for number in range(3):
        # The model keeps sending the same picture under a new title.
        scheduler.llm = scheduler.decision.backend = ScriptedPlanLLM(
            json.dumps({**plan, "title": f"Same Picture {number}"})
        )
        artwork_id = experiment(scheduler)
        event = last_event(scheduler)
        assert event["status"] == "ok", event
        saved = scheduler.db.get_artwork(artwork_id)["params"]["plan"]
        assert saved["background"] == event["result"]["data"]["canvas_colour"]
        nearest = min(
            math.dist(_hex_to_rgb(saved["background"]), _hex_to_rgb(other))
            for other in backgrounds
        )
        assert nearest > 60
        backgrounds.append(saved["background"])


def test_novelty_score_skips_mismatched_vectors() -> None:
    assert novelty_score([1.0, 0.0], []) == (1.0, None, None)
    assert novelty_score([1.0, 0.0], [(4, [1.0, 0.0, 0.0])]) == (1.0, None, None)
    novelty, nearest, similarity = novelty_score([1.0, 0.0], [(2, [0.0, 1.0]), (3, [1.0, 0.0])])
    assert (novelty, nearest, similarity) == (0.0, 3, 1.0)


def test_revise_queues_develop_and_next_tick_runs_it(studio_root: Path) -> None:
    llm = ScriptedLLM({"decision": rest_decision})
    scheduler = make_scheduler(studio_root, llm)
    artwork_id = experiment(scheduler)
    forced(scheduler, "critique")
    llm.overrides["artwork_decision"] = json.dumps(
        {"choice": "revise", "reasoning": "The forms need more tension."}
    )

    assert forced(scheduler, "decide")["status"] == "ok"
    queued = json.loads(scheduler.db.get_state()["queued_action"])
    assert queued == {"action": "develop", "params": {"artwork_id": artwork_id}}

    scheduler.run_tick()  # unforced: the queue wins over the LLM's "rest"
    event = last_event(scheduler)
    assert event["action"] == "develop", event["error"]
    assert event["status"] == "ok", event["error"]
    child = scheduler.db.get_artwork(event["result"]["data"]["artwork_id"])
    assert child["parent_id"] == artwork_id
    assert scheduler.db.get_artwork(artwork_id)["status"] == "archived"
    assert "queued_action" not in scheduler.db.get_state()
    # The new version is itself up for critique.
    assert scheduler.db.uncritiqued_artworks(1)[0]["id"] == child["id"]


def test_stale_queued_action_is_discarded(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, ScriptedLLM({"decision": rest_decision}))
    scheduler.db.set_state(
        "queued_action", json.dumps({"action": "develop", "params": {"artwork_id": 99}})
    )
    scheduler.run_tick()
    assert last_event(scheduler)["action"] == "rest"
    assert "queued_action" not in scheduler.db.get_state()


def test_revise_is_not_offered_at_max_revisions(studio_root: Path) -> None:
    edit_config(studio_root, "max_revisions: 3", "max_revisions: 0")
    llm = ScriptedLLM()
    scheduler = make_scheduler(studio_root, llm)
    experiment(scheduler)
    forced(scheduler, "critique")

    event = forced(scheduler, "decide")

    assert event["status"] == "ok", event["error"]
    request = next(r for r in llm.requests if r.get("task") == "artwork_decision")
    assert "revise" not in request["allowed_choices"]


def test_disallowed_choice_is_rejected(studio_root: Path) -> None:
    edit_config(studio_root, "max_revisions: 3", "max_revisions: 0")
    llm = ScriptedLLM(
        {"artwork_decision": json.dumps({"choice": "revise", "reasoning": "Again."})}
    )
    scheduler = make_scheduler(studio_root, llm)
    artwork_id = experiment(scheduler)
    forced(scheduler, "critique")

    event = forced(scheduler, "decide")

    assert event["status"] == "error"
    assert "not allowed" in event["error"]
    assert scheduler.db.get_artwork(artwork_id)["decision"] is None
    assert "queued_action" not in scheduler.db.get_state()


@pytest.mark.parametrize(("choice", "status"), [("archive", "archived"), ("discard", "discarded")])
def test_archive_and_discard_change_status(studio_root: Path, choice: str, status: str) -> None:
    llm = ScriptedLLM(
        {"artwork_decision": json.dumps({"choice": choice, "reasoning": "Not this one."})}
    )
    scheduler = make_scheduler(studio_root, llm)
    artwork_id = experiment(scheduler)
    forced(scheduler, "critique")
    forced(scheduler, "decide")

    artwork = scheduler.db.get_artwork(artwork_id)
    assert artwork["status"] == status
    assert artwork["decision"]["choice"] == choice
    assert (studio_root / artwork["path"]).is_file()  # kept on disk as a record


def publish_ready(scheduler: Scheduler) -> int:
    artwork_id = experiment(scheduler)
    forced(scheduler, "critique", artwork_id)
    decided = forced(scheduler, "decide", artwork_id)
    assert decided["result"]["data"]["choice"] == "publish", decided["result"]
    return artwork_id


class ScriptedPlanLLM(StubLLM):
    """Stub LLM that always draws the given plan."""

    def __init__(self, plan: str):
        super().__init__(seed=1)
        self.plan = plan

    def generate(self, context):
        if context.get("task") == "artwork_plan":
            return self.plan
        return super().generate(context)


def test_publish_without_approval_updates_gallery(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    artwork_id = publish_ready(scheduler)

    event = forced(scheduler, "publish")

    assert event["status"] == "ok", event["error"]
    artwork = scheduler.db.get_artwork(artwork_id)
    assert artwork["status"] == "published"
    assert artwork["publication"]["title"] == "Quiet Forms Study"
    index = (studio_root / "data" / "gallery" / "index.html").read_text(encoding="utf-8")
    assert "Quiet Forms Study" in index
    assert f"work-{artwork_id}" in index
    image_src = Path(artwork["path"]).name
    assert f"../artworks/{image_src}" in index


def test_publish_respects_human_approval_and_cli_review(
    studio_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit_config(studio_root, "require_human_approval: false", "require_human_approval: true")
    scheduler = make_scheduler(studio_root)
    config_arg = ["--config", str(studio_root / "config.yaml")]
    first = publish_ready(scheduler)
    forced(scheduler, "publish", first)

    assert scheduler.db.get_artwork(first)["status"] == "pending"
    assert main([*config_arg, "build-gallery"]) == 0
    index_path = studio_root / "data" / "gallery" / "index.html"
    assert f"work-{first}" not in index_path.read_text(encoding="utf-8")

    assert main([*config_arg, "approve", str(first)]) == 0
    assert scheduler.db.get_artwork(first)["status"] == "published"
    assert f"work-{first}" in index_path.read_text(encoding="utf-8")
    assert main([*config_arg, "approve", str(first)]) == 1  # no longer pending

    # A second, different-looking work to reject.
    second_id = experiment(scheduler)
    scheduler.db.set_critique(second_id, {"overall": 8, "scores": {}})
    scheduler.db.set_decision(second_id, {"choice": "publish", "reasoning": "Yes."})
    forced(scheduler, "publish", second_id)
    assert main([*config_arg, "reject", str(second_id)]) == 0
    assert scheduler.db.get_artwork(second_id)["status"] == "archived"
    actions = [e["action"] for e in scheduler.db.last_events(10)]
    assert "approve" in actions and "reject" in actions

    capsys.readouterr()
    assert main([*config_arg, "artworks", "--last", "5"]) == 0
    listing = capsys.readouterr().out
    assert "published" in listing and "archived" in listing


def test_gallery_escapes_model_text_and_writes_diary(studio_root: Path) -> None:
    llm = ScriptedLLM(
        {
            "publication": json.dumps(
                {"title": "<script>alert(1)</script> Dawn", "artist_note": "A & B <b>"}
            )
        }
    )
    scheduler = make_scheduler(studio_root, llm)
    publish_ready(scheduler)
    forced(scheduler, "reflect")
    forced(scheduler, "publish")

    gallery = studio_root / "data" / "gallery"
    index = (gallery / "index.html").read_text(encoding="utf-8")
    assert "<script>" not in index
    assert "&lt;script&gt;alert(1)&lt;/script&gt; Dawn" in index
    assert "A &amp; B &lt;b&gt;" in index
    diary = (gallery / "diary.html").read_text(encoding="utf-8")
    assert "balance curiosity" in diary


def test_gallery_shows_lineage_of_revised_work(studio_root: Path) -> None:
    llm = ScriptedLLM({"decision": rest_decision})
    scheduler = make_scheduler(studio_root, llm)
    parent = experiment(scheduler)
    forced(scheduler, "critique", parent)
    llm.overrides["artwork_decision"] = json.dumps({"choice": "revise", "reasoning": "More."})
    forced(scheduler, "decide", parent)
    scheduler.run_tick()  # queued develop
    child = last_event(scheduler)["result"]["data"]["artwork_id"]
    forced(scheduler, "critique", child)
    llm.overrides["artwork_decision"] = json.dumps({"choice": "publish", "reasoning": "Done."})
    forced(scheduler, "decide", child)
    forced(scheduler, "publish", child)

    index = (studio_root / "data" / "gallery" / "index.html").read_text(encoding="utf-8")
    assert "Earlier versions" in index
    assert f"#{parent} sketch" in index


def test_publication_naming_a_living_artist_falls_back_to_plan_title(
    studio_root: Path,
) -> None:
    llm = ScriptedLLM(
        {
            "publication": json.dumps(
                {"title": "After Yayoi Kusama", "artist_note": "An homage."}
            )
        }
    )
    scheduler = make_scheduler(studio_root, llm)
    artwork_id = publish_ready(scheduler)

    event = forced(scheduler, "publish")

    assert event["status"] == "ok", event["error"]
    publication = scheduler.db.get_artwork(artwork_id)["publication"]
    assert publication["title"] == "Quiet Forms Study"
    assert "living artist" in publication["fallback_reason"]


def test_invalid_critique_is_logged_and_loop_continues(studio_root: Path) -> None:
    llm = ScriptedLLM({"critique": "{not json", "decision": rest_decision})
    scheduler = make_scheduler(studio_root, llm)
    artwork_id = experiment(scheduler)

    event = forced(scheduler, "critique")

    assert event["status"] == "error"
    assert "critique response invalid after 2 attempts" in event["error"]
    assert scheduler.db.get_artwork(artwork_id)["critique"] is None
    assert sum(1 for r in llm.requests if r.get("task") == "critique") == 2
    scheduler.run_tick()
    assert last_event(scheduler)["status"] == "ok"


def test_reset_requires_confirmation(
    studio_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scheduler = make_scheduler(studio_root)
    experiment(scheduler)
    config_arg = ["--config", str(studio_root / "config.yaml")]

    assert main([*config_arg, "reset"]) == 0
    assert "--yes" in capsys.readouterr().out
    assert scheduler.db.artwork_counts() == {"draft": 1}

    assert main([*config_arg, "reset", "--yes"]) == 0
    assert not (studio_root / "data" / "artworks").exists()
    assert (studio_root / "data" / "studio.db").is_file()
    assert scheduler.db.artwork_counts() == {}


def test_existing_phase3_database_is_migrated(studio_root: Path) -> None:
    db_path = studio_root / "data" / "studio.db"
    db_path.parent.mkdir(parents=True)
    import sqlite3

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE artworks (id INTEGER PRIMARY KEY, parent_id INTEGER, path TEXT "
            "NOT NULL, prompt TEXT, params_json TEXT NOT NULL, stage TEXT NOT NULL, status "
            "TEXT NOT NULL, created_at TEXT NOT NULL, critique_json TEXT)"
        )
        connection.execute(
            "INSERT INTO artworks(path, prompt, params_json, stage, status, created_at) "
            "VALUES ('data/artworks/x.png', '', '{}', 'sketch', 'draft', 'now')"
        )
    connection.close()

    scheduler = make_scheduler(studio_root)

    artwork = scheduler.db.get_artwork(1)
    assert artwork["decision"] is None and artwork["publication"] is None
    assert scheduler.db.uncritiqued_artworks(1)[0]["id"] == 1


class OfflinePipelineLLM:
    """Prefers finishing work in progress, otherwise picks a random offline action."""

    def __init__(self) -> None:
        self.stub = StubLLM(seed=3)
        self.random = random.Random(3)

    def generate(self, context: dict[str, Any]) -> str:
        if context.get("task"):
            return self.stub.generate(context)
        allowed = [a["name"] for a in context["allowed_actions"]]
        for preferred in ("publish", "decide", "critique"):
            if preferred in allowed:
                action = preferred
                break
        else:
            action = self.random.choice([a for a in allowed if a in OFFLINE_ACTIONS])
        return json.dumps(
            {"action": action, "reasoning": "Testing.", "params": {}, "expected_next": None}
        )


def test_sixty_offline_ticks_run_the_full_pipeline_without_errors(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, OfflinePipelineLLM())

    for _ in range(60):
        assert scheduler.run_tick() is not None

    events = scheduler.db.last_events(200)
    assert len(events) >= 60
    errors = [(e["action"], e["error"]) for e in events if e["status"] == "error"]
    assert errors == []
    for event in events:
        allowed = event["result"].get("allowed_actions")
        if allowed:
            assert event["action"] in allowed
    counts = scheduler.db.artwork_counts()
    assert counts.get("published", 0) >= 1
    assert (studio_root / "data" / "gallery" / "index.html").is_file()


def test_reused_title_is_named_after_the_subject(studio_root: Path) -> None:
    from studio.originality import title_from_subject

    scheduler = make_scheduler(studio_root)
    first = experiment(scheduler)
    plan = scheduler.db.get_artwork(first)["params"]["plan"]
    scheduler.llm = scheduler.decision.backend = ScriptedPlanLLM(json.dumps(plan))
    second = experiment(scheduler)
    title = scheduler.db.get_artwork(second)["params"]["plan"]["title"]
    assert title == title_from_subject(plan["subject"]) == "Lighthouse on a Rocky Shore"


def test_unused_title_counts_up() -> None:
    from studio.originality import unused_title

    assert unused_title("Dawn", []) == "Dawn"
    assert unused_title("Dawn", ["dawn", "Dawn II", "Dawn III"]) == "Dawn IV"


def test_canvas_colour_is_unlike_recent_works_as_the_novelty_check_sees_it(studio_root: Path) -> None:
    import tempfile

    from PIL import Image

    from studio.backends.image_embedding import PixelGridEmbedder
    from studio.originality import RECENT_WORKS_COMPARED, novelty_score, pick_canvas_colour

    scheduler = make_scheduler(studio_root)
    embedder = PixelGridEmbedder()
    folder = Path(tempfile.mkdtemp())
    # Many solid colour fields, like the studio's early work.
    rng = random.Random(3)
    for index in range(RECENT_WORKS_COMPARED + 10):
        colour = tuple(rng.randrange(256) for _ in range(3))
        path = folder / f"{index}.png"
        Image.new("RGB", (64, 64), colour).save(path)
        artwork_id = scheduler.db.add_artwork(
            parent_id=None, path=str(path), prompt="", params={"plan": {}}, stage="sketch"
        )
        scheduler.db.add_artwork_embedding(artwork_id, embedder.embed(path), embedder.model_name)
    prior = sorted(scheduler.db.artwork_embeddings(embedder.model_name))[-RECENT_WORKS_COMPARED:]

    def canvas_novelty(colour) -> float:
        path = folder / "candidate.png"
        Image.new("RGB", (64, 64), colour).save(path)
        return novelty_score(embedder.embed(path), prior)[0]

    # The picked colour beats nearly every random colour (the old picker's way).
    baseline = sorted(
        canvas_novelty(tuple(rng.randrange(256) for _ in range(3))) for _ in range(100)
    )
    for seed in range(5):
        assert canvas_novelty(pick_canvas_colour(scheduler.db, random.Random(seed))) >= baseline[85]

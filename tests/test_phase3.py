"""Acceptance tests for bounded Pillow artwork creation and lineage."""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from studio.backends.imagegen import ArtworkPlan, DrawingOperation
from studio.config import load_config
from studio.db import Database
from studio.scheduler import Scheduler
from studio.safety import today_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def studio_root(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    shutil.copyfile(PROJECT_ROOT / "config.yaml", config_path)
    config_text = config_path.read_text(encoding="utf-8").replace(
        "vision: ollama",
        "vision: stub",
        1,
    )
    config_path.write_text(config_text, encoding="utf-8")
    return tmp_path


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


def test_experiment_writes_512_png_and_artwork_record(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)

    scheduler.run_tick(
        force_action="experiment",
        action_params={"prompt": "A quiet teal valley under a pale sun."},
    )

    event = scheduler.db.last_events(1)[0]
    artwork_id = event["result"]["data"]["artwork_id"]
    artwork = scheduler.db.get_artwork(artwork_id)
    image_path = studio_root / artwork["path"]
    with Image.open(image_path) as image:
        assert image.format == "PNG"
        assert image.size == (512, 512)
        assert len(image.getcolors(maxcolors=512 * 512)) > 1
    with Image.open(image_path) as image:
        image.verify()
    assert event["status"] == "ok"
    assert artwork["stage"] == "sketch"
    assert artwork["status"] == "draft"
    assert artwork["parent_id"] is None
    assert artwork["params"]["backend"] == "pillow"
    assert "data/artworks/" in event["result"]["summary"]


def test_stub_image_backend_still_creates_a_valid_png(studio_root: Path) -> None:
    config_path = studio_root / "config.yaml"
    config_text = config_path.read_text(encoding="utf-8").replace(
        "image: pillow",
        "image: stub",
        1,
    )
    config_path.write_text(config_text, encoding="utf-8")
    scheduler = make_scheduler(studio_root)

    scheduler.run_tick(force_action="experiment")

    event = scheduler.db.last_events(1)[0]
    artwork = scheduler.db.get_artwork(event["result"]["data"]["artwork_id"])
    with Image.open(studio_root / artwork["path"]) as image:
        assert image.format == "PNG"
        assert image.size == (512, 512)
    assert event["status"] == "ok"
    assert artwork["params"]["backend"] == "stub"


def test_develop_is_not_allowed_without_a_draft_parent(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)

    scheduler.run_tick(force_action="develop")

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "error"
    assert "develop" not in event["result"]["allowed_actions"]
    assert "not currently allowed" in event["error"]


def test_develop_creates_new_child_without_overwriting_parent(
    studio_root: Path,
) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="experiment")
    parent = scheduler.db.developable_artworks(limit=1)[0]
    original_bytes = (studio_root / parent["path"]).read_bytes()

    scheduler.run_tick(
        force_action="develop",
        action_params={"artwork_id": parent["id"], "prompt": "Add a finer foreground line."},
    )

    event = scheduler.db.last_events(1)[0]
    child = scheduler.db.get_artwork(event["result"]["data"]["artwork_id"])
    assert event["status"] == "ok"
    assert child["parent_id"] == parent["id"]
    assert child["stage"] == "developed"
    assert child["path"] != parent["path"]
    assert (studio_root / parent["path"]).read_bytes() == original_bytes
    assert (studio_root / child["path"]).is_file()


def test_experiment_rejects_blocklisted_artist_before_llm_call(
    studio_root: Path,
) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(
        force_action="experiment",
        action_params={"prompt": "Paint it in the style of Yayoi Kusama."},
    )

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "error"
    assert "blocked living artist" in event["error"]
    assert scheduler.db.cap_count(today_key(), "llm_calls") == 0
    assert scheduler.db.artwork_counts() == {}


def test_invalid_plan_retries_once_then_fails_without_saving(
    studio_root: Path,
) -> None:
    class InvalidPlanLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, context: dict) -> str:
            assert context["task"] == "artwork_plan"
            self.calls += 1
            return json.dumps({"title": "Missing required drawing fields"})

    backend = InvalidPlanLLM()
    scheduler = make_scheduler(studio_root, backend)

    scheduler.run_tick(force_action="experiment")

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "error"
    assert backend.calls == 2
    assert scheduler.db.artwork_counts() == {}
    assert not list((studio_root / "data" / "artworks").glob("*.png"))


def test_model_generated_blocklisted_name_is_rejected(studio_root: Path) -> None:
    class BlocklistedPlanLLM:
        def generate(self, context: dict) -> str:
            assert context["task"] == "artwork_plan"
            return json.dumps(
                {
                    "title": "Rejected",
                    "artist_note": "Inspired by Yayoi Kusama.",
                    "composition": "A simple scene.",
                    "background": "#FFFFFF",
                    "operations": [
                        {
                            "kind": "line",
                            "points": [[0, 0], [1000, 1000]],
                            "fill": "#000000",
                        }
                    ],
                }
            )

    scheduler = make_scheduler(studio_root, BlocklistedPlanLLM())

    scheduler.run_tick(force_action="experiment")

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "error"
    assert "blocked living artist" in event["error"]
    assert scheduler.db.artwork_counts() == {}
    assert not list((studio_root / "data" / "artworks").glob("*.png"))


def test_drawing_plan_rejects_out_of_range_points_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        DrawingOperation(
            kind="line",
            points=[[0, 0], [1001, 1000]],
            fill="#FFFFFF",
        )
    with pytest.raises(ValidationError):
        ArtworkPlan.model_validate(
            {
                "title": "Safe",
                "artist_note": "A note",
                "composition": "A simple scene",
                "background": "#FFFFFF",
                "operations": [
                    {"kind": "line", "points": [[0, 0], [1000, 1000]], "fill": "#000000"}
                ],
                "script": "not accepted",
            }
        )


def test_disk_limit_prevents_artifact_and_artwork_row(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    data_size = sum(
        path.stat().st_size
        for path in (studio_root / "data").rglob("*")
        if path.is_file()
    )
    scheduler.config.safety.max_disk_gb = (data_size + 1) / 1024**3
    context = {
        "db": scheduler.db,
        "project_root": studio_root,
        "get_image_backend": scheduler._get_image_backend,
        "image_size": 512,
        "max_artwork_bytes": 15 * 1024 * 1024,
        "max_disk_bytes": data_size + 1,
        "image_backend_name": "pillow",
    }
    plan = ArtworkPlan.model_validate(
        {
            "title": "Small Study",
            "artist_note": "A quiet study.",
            "composition": "A line across open space.",
            "background": "#FFFFFF",
            "operations": [
                {"kind": "line", "points": [[0, 0], [1000, 1000]], "fill": "#000000"}
            ],
        }
    )

    from studio.actions.artwork_generation import save_artwork

    with pytest.raises(RuntimeError, match="disk limit"):
        save_artwork(plan, "", "sketch", None, context)
    assert scheduler.db.artwork_counts() == {}
    assert not (studio_root / "data" / "artworks").exists()

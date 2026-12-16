"""The Progress tab's numbers."""

from pathlib import Path

from test_phase4 import experiment, forced, make_scheduler, studio_root  # noqa: F401
from test_webui import PanelClient, panel  # noqa: F401

from studio.progress import progress_report


def test_report_follows_scores_ratings_actions_and_layouts(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    ids = [experiment(scheduler) for _ in range(3)]
    for artwork_id in ids:
        forced(scheduler, "critique", artwork_id)
    scheduler.db.rate_artwork(ids[0], 1)
    scheduler.db.rate_artwork(ids[1], -1)

    report = progress_report(scheduler.db)

    assert [w["id"] for w in report["works"]] == ids
    assert all(w["overall"] is not None and w["matches_intent"] for w in report["works"])
    summary = report["summary"]
    assert summary["critiqued"] == 3 and summary["recent_score"] is not None
    assert summary["earlier_score"] is None  # fewer than two windows of critiques
    assert summary["intent_judged"] == 3
    assert (summary["liked"], summary["disliked"]) == (1, 1)
    assert report["actions"]["counts"] == {"experiment": 3, "critique": 3}
    assert sum(layout["works"] for layout in report["layouts"]) == 3


def test_progress_endpoint(panel: PanelClient) -> None:  # noqa: F811
    panel.run("experiment")
    report = panel.get("/api/progress")
    assert report["summary"]["works_made"] == 1
    assert set(report) == {"works", "summary", "actions", "series", "layouts"}


def test_process_follows_a_work_from_sketch_to_latest_revision(panel: PanelClient) -> None:  # noqa: F811
    panel.run("experiment")
    sketch = panel.get("/api/artworks")[0]["id"]
    job = panel.run("develop", {"artwork_id": sketch})
    revision = job["result"]["events"][0]["data"]["artwork_id"]

    for start in (sketch, revision):
        steps = panel.get(f"/api/artworks/{start}/process")["steps"]
        assert [s["id"] for s in steps] == [sketch, revision]
    first, second = steps
    assert first["made_by"]["action"] == "experiment" and first["made_by"]["challenge"]
    assert first["made_by"]["layout_description"]
    assert second["made_by"]["action"] == "develop"
    assert panel.request("GET", "/api/artworks/999/process")[0] == 404

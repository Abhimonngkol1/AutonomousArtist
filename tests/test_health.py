"""The watchdog's view: actions that keep failing or being skipped, and system requests."""

from pathlib import Path

from test_phase4 import make_scheduler, studio_root  # noqa: F401

from studio.cli import main
from studio.health import health_report
from studio.improvement_requests import request_system_fix, requests_for_prompt


def log(db, action: str, status: str, summary: str = "", error: str | None = None) -> None:
    tick = db.create_tick("test")
    db.add_event(tick, action, {}, {"summary": summary}, status, error, 0.0)


def test_repeated_skips_and_any_error_are_flagged(studio_root: Path) -> None:
    db = make_scheduler(studio_root).db
    for _ in range(4):
        log(db, "research", "skipped", "Nothing new to research: 'x'.")
    log(db, "research", "ok", "Researched y.")
    log(db, "experiment", "error", error="Traceback...\nValueError: All 3 drawing plans were rejected")
    for _ in range(5):
        log(db, "read_book", "ok", "Read a part.")
    log(db, "study_artwork", "skipped", "Nothing to study.")

    report = health_report(db, events=50)
    flagged = {p["action"]: p for p in report["problems"]}
    assert set(flagged) == {"research", "experiment"}  # one skip is not a pattern
    assert flagged["research"]["skipped"] == 4
    assert flagged["research"]["most_common_reason"].startswith("Nothing new to research")
    assert flagged["experiment"]["latest_reason"] == "ValueError: All 3 drawing plans were rejected"
    assert report["per_action"]["read_book"] == {"ok": 5}


def test_a_system_request_reaches_you_but_never_the_artist(studio_root: Path) -> None:
    db = make_scheduler(studio_root).db
    first = request_system_fix(db, "Restart Ollama: it returns HTTP 500", "Every tick fails.")
    again = request_system_fix(db, "Restart Ollama: it returns HTTP 500", "Still failing.")
    assert first["result"] == "new request" and again["result"] == "felt again"
    assert all(r["kind"] == "system" for r in db.list_requests("open"))
    assert requests_for_prompt(db) == []
    assert [r["ask"] for r in health_report(db)["open_system_requests"]] == [
        "Restart Ollama: it returns HTTP 500"
    ]


def test_the_cli_files_a_system_request(studio_root: Path, capsys) -> None:
    make_scheduler(studio_root)
    config = str(studio_root / "config.yaml")
    assert main(["--config", config, "system-request", "Free some disk space", "--why", "Disk full"]) == 0
    assert "new request" in capsys.readouterr().out
    assert main(["--config", config, "health", "--last", "10"]) == 0
    assert '"open_system_requests"' in capsys.readouterr().out


def test_research_rests_after_visits_that_find_nothing_new(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    db = scheduler.db
    log(db, "research", "skipped", "Nothing new to research: 'a'.")
    assert scheduler._fruitless_research() is None  # one empty visit is fine
    log(db, "read_book", "ok", "Read a part.")
    log(db, "research", "skipped", "Nothing new to research: 'b'.")
    assert "found nothing new" in scheduler._fruitless_research()
    research = next(i for i in scheduler.action_availability() if i["name"] == "research")
    assert not research["artist_may_choose"]  # (boredom may give its own reason first)
    for _ in range(10):
        log(db, "read_book", "ok", "Read a part.")
    assert scheduler._fruitless_research() is None  # rested long enough


def test_research_rests_longer_after_each_fruitless_visit(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    db = scheduler.db
    for _ in range(4):  # four empty visits in a row: rest 30 events
        log(db, "research", "skipped", "Nothing new to research: 'x'.")
    for _ in range(25):
        log(db, "read_book", "ok", "Read a part.")
    assert "do 5 other thing(s)" in scheduler._fruitless_research()
    log(db, "research", "ok", "Researched y.")  # a visit that found something resets it
    assert scheduler._fruitless_research() is None

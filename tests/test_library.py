"""The library: books stored offline, read one section at a time, practised in sketches."""

import json
from pathlib import Path

import pytest
from conftest import write_offline_config

from studio.cli import main
from studio.config import load_config
from studio.db import Database
from studio.library import (
    LIBRARY_DIR,
    MIN_SECTION_CHARS,
    add_book_text,
    download_gutenberg,
    split_sections,
    strip_gutenberg_boilerplate,
)
from studio.scheduler import Scheduler
from studio.sources.http import SourceRequestError

PARAGRAPH = (
    "Notan is the massing of dark and light. Arrange a few large masses first, "
    "then divide them with care, so that every area has a clear part to play. "
)
BOOK = (
    "The Project Gutenberg eBook of Composition\n\nTitle: Composition\nAuthor: Arthur W. Dow\n\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK COMPOSITION ***\n\n"
    + "\n\n".join(PARAGRAPH * 6 for _ in range(6))
    + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK COMPOSITION ***\n\nLicence text here.\n"
)


@pytest.fixture
def studio_root(tmp_path: Path) -> Path:
    write_offline_config(tmp_path / "config.yaml")
    return tmp_path


def make_scheduler(root: Path) -> Scheduler:
    config, _ = load_config(root / "config.yaml")
    scheduler = Scheduler(config, root, db=Database(root / "data" / "studio.db"))
    scheduler.initialize()
    return scheduler


def last_event(scheduler: Scheduler, action: str) -> dict:
    return [e for e in scheduler.db.last_events(10) if e["action"] == action][-1]


def test_boilerplate_is_stripped_and_book_split_into_sections() -> None:
    body = strip_gutenberg_boilerplate(BOOK)
    assert body.startswith("Notan") and "Licence" not in body and "START OF" not in body
    sections = split_sections(body, target=1500)
    assert len(sections) >= 4
    assert all(len(section) <= 1500 for section in sections)
    assert "".join(sections).replace("\n", "").replace(" ", "") == body.replace("\n", "").replace(" ", "")


def test_a_huge_paragraph_is_cut_at_sentence_ends() -> None:
    sections = split_sections(PARAGRAPH * 40, target=1000)
    # A short tail is merged into the last section rather than left on its own.
    assert len(sections) > 3 and all(len(s) <= 1000 for s in sections[:-1])
    assert len(sections[-1]) <= 1000 + MIN_SECTION_CHARS
    assert all(s.rstrip().endswith(".") for s in sections)


def test_read_book_needs_a_book(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    allowed = {a["name"]: a for a in scheduler.action_availability()}
    assert not allowed["read_book"]["allowed"]
    assert "library" in allowed["read_book"]["reason"]


def test_reading_a_section_saves_a_lesson_and_the_next_sketch_practises_it(
    studio_root: Path,
) -> None:
    scheduler = make_scheduler(studio_root)
    book, added = add_book_text(scheduler.db, studio_root, BOOK, "Composition", "Arthur W. Dow")
    assert added and book["sections"] >= 1
    assert (studio_root / LIBRARY_DIR / "composition.txt").is_file()

    scheduler.run_tick(force_action="read_book")
    event = last_event(scheduler, "read_book")
    assert event["status"] == "ok", event["error"]
    data = event["result"]["data"]
    assert data["section"] == 1 and data["lesson"] and data["exercise"]
    memories = [m["text"] for m in scheduler.db.all_memories()]
    assert any(text.startswith("From Composition (Arthur W. Dow), part 1") for text in memories)
    assert scheduler.db.current_book()["next_section"] == 1

    scheduler.run_tick(force_action="experiment")
    sketch = last_event(scheduler, "experiment")["result"]["data"]
    assert sketch["practising_reading"] is True
    assert sketch["creative_challenge"].startswith("Practise what you read in Composition:")
    assert data["exercise"] in sketch["creative_challenge"]

    scheduler.run_tick(force_action="experiment")  # exercise used up: back to challenges
    assert last_event(scheduler, "experiment")["result"]["data"]["practising_reading"] is False


def test_the_artist_finishes_a_book_and_moves_to_the_next(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    first, _ = add_book_text(scheduler.db, studio_root, PARAGRAPH * 3, "Short Book", "A")
    add_book_text(scheduler.db, studio_root, PARAGRAPH * 3, "Second Book", "B")
    assert first["sections"] == 1

    scheduler.run_tick(force_action="read_book")
    event = last_event(scheduler, "read_book")
    assert event["result"]["data"]["finished_book"] is True
    assert "finished the book" in event["result"]["summary"]
    assert scheduler.db.current_book()["title"] == "Second Book"


def test_adding_the_same_book_twice_keeps_one(studio_root: Path) -> None:
    db = make_scheduler(studio_root).db
    add_book_text(db, studio_root, BOOK, "Composition")
    _, added = add_book_text(db, studio_root, BOOK, "Composition")
    assert not added and len(db.list_books()) == 1


class FakeBookHTTP:
    def __init__(self, final_url: str | None = None):
        self.final_url = final_url
        self.urls: list[str] = []

    def get_bytes(self, url, max_bytes, extra_headers=None):
        self.urls.append(url)
        return BOOK.encode("utf-8"), self.final_url or url


def test_gutenberg_download_reads_title_and_author(studio_root: Path) -> None:
    db = make_scheduler(studio_root).db
    http = FakeBookHTTP()
    book, added = download_gutenberg(db, studio_root, 45410, http=http)
    assert http.urls == ["https://www.gutenberg.org/cache/epub/45410/pg45410.txt"]
    assert added and book["title"] == "Composition" and book["author"] == "Arthur W. Dow"
    assert book["url"] == "https://www.gutenberg.org/ebooks/45410"


def test_gutenberg_download_refuses_a_redirect_elsewhere(studio_root: Path) -> None:
    db = make_scheduler(studio_root).db
    with pytest.raises(SourceRequestError):
        download_gutenberg(db, studio_root, 1, http=FakeBookHTTP("https://example.com/x.txt"))
    assert db.list_books() == []


def test_library_cli_adds_a_file_and_lists_progress(studio_root: Path, capsys) -> None:
    text_file = studio_root / "notes.txt"
    text_file.write_text(PARAGRAPH * 4, encoding="utf-8")
    config = str(studio_root / "config.yaml")
    assert main(["--config", config, "library", "add-file", str(text_file), "--title", "My Notes"]) == 0
    assert main(["--config", config, "library"]) == 0
    out = capsys.readouterr().out
    assert "Added: My Notes" in out and "My Notes" in out and "part 1 of 1" in out


def test_book_text_reaches_the_model_only_as_quoted_data(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    seen: list[dict] = []
    original = scheduler.llm.generate

    def spy(context):
        seen.append(context)
        return original(context)

    scheduler.llm.generate = spy
    add_book_text(scheduler.db, studio_root, PARAGRAPH * 3, "Short Book")
    scheduler.run_tick(force_action="read_book")
    request = [c for c in seen if c.get("task") == "book_lesson"][0]
    payload = json.loads(request["user_prompt"])
    assert payload["quoted_section"].startswith("BEGIN UNTRUSTED SOURCE DATA")
    assert "Notan" in payload["quoted_section"]


def test_windows_line_endings_keep_the_section_count(studio_root: Path) -> None:
    from studio.library import book_sections

    db = make_scheduler(studio_root).db
    windows_text = BOOK.replace("\n", "\r\n")
    book, _ = add_book_text(db, studio_root, windows_text, "Composition")
    assert len(book_sections(studio_root, book)) == book["sections"]
    # A file saved by the old code, with a doubled \r on every line, reads the same.
    path = studio_root / book["local_path"]
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\r\n"))
    assert len(book_sections(studio_root, book)) == book["sections"]


def test_a_book_shorter_than_recorded_is_finished_not_an_error(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    first, _ = add_book_text(scheduler.db, studio_root, PARAGRAPH * 3, "Short Book")
    add_book_text(scheduler.db, studio_root, PARAGRAPH * 3, "Second Book")
    with scheduler.db.connect() as connection:  # recorded as longer than its text
        connection.execute("UPDATE books SET sections = 5, next_section = 1 WHERE id = ?", (first["id"],))

    scheduler.run_tick(force_action="read_book")

    event = last_event(scheduler, "read_book")
    assert event["status"] == "ok", event["error"]
    assert event["result"]["data"]["book"] == "Second Book"
    assert scheduler.db.list_books()[0]["finished_at"] is not None


def test_art_books_and_inspiration_take_turns(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    seen: list[dict] = []
    original = scheduler.llm.generate

    def spy(context):
        seen.append(context)
        return original(context)

    scheduler.llm.generate = spy
    add_book_text(scheduler.db, studio_root, PARAGRAPH * 60, "Composition", "Dow")
    add_book_text(scheduler.db, studio_root, PARAGRAPH * 60, "Gitanjali", "Tagore", kind="inspiration")

    books = []
    for _ in range(4):
        scheduler.run_tick(force_action="read_book")
        books.append(last_event(scheduler, "read_book")["result"]["data"]["book"])
    assert books == ["Composition", "Gitanjali", "Composition", "Gitanjali"]

    lessons = [c for c in seen if c.get("task") == "book_lesson"]
    assert "studying a book on art" in lessons[0]["system_prompt"]
    assert "not about art" in lessons[1]["system_prompt"]
    assert "What stayed with me" in last_event(scheduler, "read_book")["result"]["summary"]

    # The next sketch paints what stayed with it, rather than practising a technique.
    scheduler.run_tick(force_action="experiment")
    challenge = last_event(scheduler, "experiment")["result"]["data"]["creative_challenge"]
    assert challenge.startswith("Paint what stayed with you from Gitanjali")


def test_library_cli_marks_inspiration_books(studio_root: Path, capsys) -> None:
    text = studio_root / "poems.txt"
    text.write_text(PARAGRAPH * 3, encoding="utf-8")
    config = str(studio_root / "config.yaml")
    assert main(["--config", config, "library", "add-file", str(text), "--title", "Poems", "--inspiration"]) == 0
    main(["--config", config, "library", "list"])
    assert "(inspiration)" in capsys.readouterr().out

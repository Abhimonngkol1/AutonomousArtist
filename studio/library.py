"""The artist's library: public-domain art books, read one section at a time.

Wikipedia explains what something is; a teaching book explains how to do it.
The books recommended here were chosen because their lessons suit what the
artist can actually draw: flat shapes, line, dark-and-light massing, colour
harmony, rhythm, and balance. They are stored as plain text under
data/library, so reading needs no internet. Each section read leaves a lesson
in memory and an exercise that the next experiment practises.
"""

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .db import Database
from .sources.http import PublicAPIClient, SourceRequestError

LIBRARY_DIR = Path("data") / "library"
# About 900 tokens: leaves room for the instructions in a small model's context.
SECTION_CHARS = 3500
MIN_SECTION_CHARS = 400
MAX_BOOK_BYTES = 5 * 1024 * 1024
GUTENBERG_HOSTS = {"www.gutenberg.org", "gutenberg.org"}
GUTENBERG_LICENSE = "Public domain in the USA (Project Gutenberg)"
PRACTICE_KEY = "practice_exercises"
MAX_PRACTICE = 3

# (Project Gutenberg number, title, author), in a sensible reading order.
RECOMMENDED_BOOKS = (
    (45410, "Composition", "Arthur Wesley Dow"),
    (74765, "A Theory of Pure Design: Harmony, Balance, Rhythm", "Denman Waldo Ross"),
    (76939, "The Laws of Contrast of Colour", "M. E. Chevreul"),
    (26054, "A Color Notation", "A. H. Munsell"),
    (5321, "Concerning the Spiritual in Art", "Wassily Kandinsky"),
    (25290, "Line and Form", "Walter Crane"),
    (39749, "Principles of Decorative Design", "Christopher Dresser"),
    (30325, "The Elements of Drawing", "John Ruskin"),
)

# Not about art: poetry and nature writing to look at the world through. The artist
# reads these for images and feelings to paint, not for technique.
INSPIRATION_BOOKS = (
    (12242, "Poems by Emily Dickinson", "Emily Dickinson"),
    (32540, "My First Summer in the Sierra", "John Muir"),
    (7164, "Gitanjali", "Rabindranath Tagore"),
    (1408, "The Natural History of Selborne", "Gilbert White"),
    (1322, "Leaves of Grass", "Walt Whitman"),
    (205, "Walden", "Henry David Thoreau"),
)

_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*", re.I)
_END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


def normalize_newlines(text: str) -> str:
    """Plain \\n line breaks, also repairing files saved with doubled \\r on Windows."""
    return text.replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")


def strip_gutenberg_boilerplate(text: str) -> str:
    """Keep only the book itself, without Project Gutenberg's header and licence."""
    start = _START.search(text)
    if start:
        text = text[start.end():]
    end = _END.search(text)
    if end:
        text = text[: end.start()]
    return text.strip()


def split_sections(text: str, target: int = SECTION_CHARS) -> list[str]:
    """Split a book into readable sections at paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [
        " ".join(line.strip() for line in block.splitlines() if line.strip())
        for block in re.split(r"\n\s*\n", text)
    ]
    pieces: list[str] = []
    for paragraph in filter(None, paragraphs):
        while len(paragraph) > target:  # a very long paragraph: cut at a sentence end
            cut = paragraph.rfind(". ", 0, target)
            cut = cut + 1 if cut > target // 2 else target
            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if paragraph:
            pieces.append(paragraph)
    sections: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > target:
            sections.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        if sections and len(current) < MIN_SECTION_CHARS:
            sections[-1] += "\n\n" + current
        else:
            sections.append(current)
    return sections


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")[:60] or "book"


def add_book_text(
    db: Database,
    project_root: Path,
    text: str,
    title: str,
    author: str = "",
    url: str = "",
    license_name: str = "",
    kind: str = "art",
) -> tuple[dict[str, Any], bool]:
    """Save a book's text to the library; returns (book, newly added)."""
    title = title.strip()[:200] or "Untitled book"
    body = strip_gutenberg_boilerplate(normalize_newlines(text))
    sections = split_sections(body)
    if not sections:
        raise ValueError(f"'{title}' has no readable text.")
    library = Path(project_root).resolve() / LIBRARY_DIR
    library.mkdir(parents=True, exist_ok=True)
    relative = (LIBRARY_DIR / f"{_slug(title)}.txt").as_posix()
    destination = Path(project_root).resolve() / relative
    if not destination.exists():
        # newline="\n": on Windows, text mode would otherwise add a \r to every line.
        destination.write_text(body, encoding="utf-8", newline="\n")
    book_id, inserted = db.add_book(
        title, author.strip()[:200], url, license_name, relative, len(sections), kind
    )
    book = next(book for book in db.list_books() if book["id"] == book_id)
    return book, inserted


def download_gutenberg(
    db: Database,
    project_root: Path,
    number: int,
    title: str | None = None,
    author: str | None = None,
    http: PublicAPIClient | None = None,
    kind: str = "art",
) -> tuple[dict[str, Any], bool]:
    """Download a public-domain book from Project Gutenberg into the library."""
    if number < 1:
        raise ValueError("A Project Gutenberg book number must be positive.")
    http = http or PublicAPIClient(
        user_agent="StudioAutonomousArtist/0.1 (reading public-domain books)",
        timeout_seconds=30,
    )
    url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
    data, final_url = http.get_bytes(url, MAX_BOOK_BYTES, extra_headers={"Accept": "text/plain"})
    if urlparse(final_url).hostname not in GUTENBERG_HOSTS:
        raise SourceRequestError("The book download was redirected away from Project Gutenberg.")
    text = data.decode("utf-8", errors="replace")
    header = text[:3000]
    found_title = re.search(r"^Title:\s*(.+)$", header, re.M)
    found_author = re.search(r"^Author:\s*(.+)$", header, re.M)
    return add_book_text(
        db,
        project_root,
        text,
        title or (found_title.group(1).strip() if found_title else f"Gutenberg book {number}"),
        author or (found_author.group(1).strip() if found_author else ""),
        f"https://www.gutenberg.org/ebooks/{number}",
        GUTENBERG_LICENSE,
        kind,
    )


def book_sections(project_root: Path, book: dict[str, Any]) -> list[str]:
    """All sections of a stored book, split the same way as when it was added."""
    path = (Path(project_root).resolve() / book["local_path"]).resolve()
    library = (Path(project_root).resolve() / LIBRARY_DIR).resolve()
    if library not in path.parents:
        raise ValueError("Book file is outside the library folder.")
    # Read bytes, not text: text mode would turn a doubled \r into an extra blank line.
    return split_sections(normalize_newlines(path.read_bytes().decode("utf-8", errors="replace")))


def read_section(project_root: Path, book: dict[str, Any], index: int) -> str | None:
    """The text of one section of a stored book, or None past its end."""
    sections = book_sections(project_root, book)
    if index < 0:
        raise ValueError("Section numbers start at 1.")
    return sections[index] if index < len(sections) else None


LAST_READ_KIND_KEY = "last_read_kind"


def next_book(db: Database) -> dict[str, Any] | None:
    """The book to read next: art books and inspiration take turns when both wait."""
    waiting = {kind: book for kind in ("art", "inspiration") if (book := db.current_book(kind))}
    if not waiting:
        return None
    last = db.get_state().get(LAST_READ_KIND_KEY)
    for kind in ("art", "inspiration"):
        if kind in waiting and kind != last:
            return waiting[kind]
    return next(iter(waiting.values()))


def note_book_read(db: Database, book: dict[str, Any]) -> None:
    db.set_state(LAST_READ_KIND_KEY, book.get("kind") or "art")


def reading_status(db: Database) -> dict[str, Any] | None:
    """What the artist is reading now, for prompts and the control panel."""
    book = next_book(db)
    if book is None:
        return None
    return {
        "title": book["title"],
        "author": book["author"],
        "kind": book.get("kind") or "art",
        "next_section": book["next_section"] + 1,
        "sections": book["sections"],
    }


def _practice(db: Database) -> list[dict[str, str]]:
    try:
        items = json.loads(db.get_state().get(PRACTICE_KEY) or "[]")
    except json.JSONDecodeError:
        return []
    return [item for item in items if isinstance(item, dict) and item.get("exercise")]


def add_practice_exercise(
    db: Database, exercise: str, book_title: str, kind: str = "art"
) -> None:
    """Remember an exercise from a book so the next experiment practises it."""
    exercise = exercise.strip()
    if not exercise:
        return
    items = [*_practice(db), {"exercise": exercise[:400], "book": book_title[:200], "kind": kind}]
    db.set_state(PRACTICE_KEY, json.dumps(items[-MAX_PRACTICE:], ensure_ascii=False))


def take_practice_exercise(db: Database) -> dict[str, str] | None:
    """The newest exercise waiting to be practised (what it just read), removed."""
    items = _practice(db)
    if not items:
        return None
    db.set_state(PRACTICE_KEY, json.dumps(items[:-1], ensure_ascii=False))
    return items[-1]

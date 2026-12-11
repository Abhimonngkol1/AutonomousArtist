"""Static HTML gallery of published works and the studio diary."""

import os
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .db import Database

STYLE = """
body { font-family: Georgia, serif; margin: 0; background: #f6f3ee; color: #222; }
header { padding: 2rem 2rem 1rem; border-bottom: 1px solid #ddd; }
header a { margin-right: 1rem; color: #555; }
main { max-width: 960px; margin: 0 auto; padding: 1.5rem 2rem 3rem; }
article { background: #fff; margin: 0 0 2.5rem; padding: 1.5rem; border-radius: 6px;
          box-shadow: 0 1px 3px rgba(0,0,0,.08); }
article img.work { width: 100%; max-width: 512px; display: block; margin-bottom: 1rem; }
h2 { margin: .2rem 0 .6rem; }
.note { font-style: italic; line-height: 1.5; }
.meta, .scores { font-family: system-ui, sans-serif; font-size: .85rem; color: #666; }
.lineage { display: flex; flex-wrap: wrap; gap: .75rem; margin-top: 1rem; }
.lineage figure { margin: 0; font-family: system-ui, sans-serif; font-size: .75rem; color: #666; }
.lineage img { width: 96px; height: 96px; display: block; }
.entry { background: #fff; padding: 1rem 1.25rem; margin-bottom: 1rem; border-radius: 6px; }
.entry pre { white-space: pre-wrap; font-family: Georgia, serif; margin: .4rem 0 0; }
.empty { color: #777; font-style: italic; }
"""


def _image_href(project_root: Path, gallery_dir: Path, relative_path: str) -> str | None:
    """Return a URL-quoted path from the gallery to an artwork, or None if unsafe."""
    root = project_root.resolve()
    image = (root / relative_path).resolve()
    try:
        image.relative_to((root / "data" / "artworks").resolve())
    except ValueError:
        return None
    return quote(Path(os.path.relpath(image, gallery_dir.resolve())).as_posix())


def _page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
        "<header><h1>Studio</h1><nav><a href=\"index.html\">Works</a>"
        "<a href=\"diary.html\">Diary</a></nav></header>\n"
        f"<main>\n{body}\n</main>\n</body>\n</html>\n"
    )


def _artwork_section(
    artwork: dict[str, Any],
    lineage: list[dict[str, Any]],
    project_root: Path,
    gallery_dir: Path,
) -> str:
    publication = artwork.get("publication") or {}
    critique = artwork.get("critique") or {}
    title = publication.get("title") or f"Untitled {artwork['id']}"
    parts = [f"<article id=\"work-{int(artwork['id'])}\">"]
    href = _image_href(project_root, gallery_dir, artwork["path"])
    if href:
        parts.append(f"<img class=\"work\" src=\"{escape(href)}\" alt=\"{escape(title)}\">")
    parts.append(f"<h2>{escape(title)}</h2>")
    parts.append(f"<p class=\"note\">{escape(publication.get('artist_note', ''))}</p>")
    parts.append(
        "<p class=\"meta\">"
        f"Work #{int(artwork['id'])} · {escape(artwork['stage'])} · "
        f"published {escape(str(publication.get('published_at', '')))[:10]}</p>"
    )
    scores = critique.get("scores") or {}
    if scores:
        score_text = ", ".join(
            f"{escape(name.replace('_', ' '))} {int(value)}" for name, value in scores.items()
        )
        parts.append(
            f"<p class=\"scores\">Self-critique: {score_text} · overall "
            f"{escape(str(critique.get('overall', '')))} · novelty "
            f"{escape(str(critique.get('novelty', '')))}</p>"
        )
    if lineage:
        parts.append("<p class=\"meta\">Earlier versions:</p><div class=\"lineage\">")
        for ancestor in lineage:
            ancestor_href = _image_href(project_root, gallery_dir, ancestor["path"])
            plan_title = (ancestor["params"].get("plan") or {}).get("title", "")
            caption = f"#{int(ancestor['id'])} {ancestor['stage']}"
            image = (
                f"<img src=\"{escape(ancestor_href)}\" alt=\"{escape(str(plan_title))}\">"
                if ancestor_href
                else ""
            )
            parts.append(f"<figure>{image}<figcaption>{escape(caption)}</figcaption></figure>")
        parts.append("</div>")
    parts.append("</article>")
    return "\n".join(parts)


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def build_gallery(project_root: Path, db: Database) -> Path:
    """Write data/gallery/index.html and diary.html; return the index path."""
    gallery_dir = project_root / "data" / "gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)

    works = db.published_artworks()
    if works:
        body = "\n".join(
            _artwork_section(work, db.artwork_lineage(int(work["id"])), project_root, gallery_dir)
            for work in works
        )
    else:
        body = "<p class=\"empty\">Nothing has been published yet.</p>"
    statement = db.latest_statement()
    if statement:
        body = f"<p class=\"note\">{escape(statement)}</p>\n" + body
    index_path = gallery_dir / "index.html"
    _write_atomic(index_path, _page("Studio gallery", body))

    entries = list(reversed(db.last_diary_entries(500)))
    if entries:
        diary_body = "\n".join(
            "<div class=\"entry\">"
            f"<span class=\"meta\">{escape(str(entry['ts'])[:19])} · {escape(entry['kind'])}</span>"
            f"<pre>{escape(entry['text'])}</pre></div>"
            for entry in entries
        )
    else:
        diary_body = "<p class=\"empty\">The diary is empty.</p>"
    _write_atomic(gallery_dir / "diary.html", _page("Studio diary", diary_body))
    return index_path

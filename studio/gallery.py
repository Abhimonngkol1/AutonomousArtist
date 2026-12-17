"""Static HTML gallery: published works, a catalogue of each series, and the diary."""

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
.catalogue { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 1rem;
             margin-top: 1rem; }
.catalogue figure { margin: 0; font-family: system-ui, sans-serif; font-size: .75rem; color: #555; }
.catalogue img { width: 100%; aspect-ratio: 1; object-fit: cover; display: block; border-radius: 3px; }
.catalogue a { color: inherit; text-decoration: none; }
.catalogue figcaption strong { display: block; color: #222; font-size: .8rem; }
.status { font-family: system-ui, sans-serif; font-size: .75rem; padding: .1rem .45rem;
          border-radius: 9px; background: #eee; margin-left: .4rem; vertical-align: middle; }
.status.open { background: #e3f0e3; }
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
        "<a href=\"series.html\">Series</a><a href=\"diary.html\">Diary</a></nav></header>\n"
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


def _series_section(
    series: dict[str, Any], works: list[dict[str, Any]], project_root: Path, gallery_dir: Path
) -> str:
    """One series: its theme, goal and outcome, and every work in it as a thumbnail."""
    status = str(series.get("status") or "")
    started = str(series.get("created_at") or "")[:10]
    ended = str(series.get("ended_at") or "")[:10]
    sketches = [w for w in works if w["stage"] == "sketch"]
    parts = [
        f"<article id=\"series-{int(series['id'])}\">",
        f"<h2>{escape(str(series['theme']))}"
        f"<span class=\"status {escape(status)}\">{escape(status)}</span></h2>",
        f"<p class=\"meta\">Series {int(series['id'])} · {len(sketches)} of "
        f"{int(series.get('planned_count') or 0)} planned works · started {escape(started)}"
        + (f" · ended {escape(ended)}" if ended else "")
        + "</p>",
        f"<p class=\"note\">{escape(str(series.get('goal') or ''))}</p>",
    ]
    if series.get("reflection"):
        parts.append(f"<p class=\"meta\">What it learned: {escape(str(series['reflection']))}</p>")
    if not works:
        parts.append("<p class=\"empty\">No works yet.</p>")
    else:
        part_of = {int(w["id"]): number for number, w in enumerate(sketches, 1)}
        parts.append("<div class=\"catalogue\">")
        for work in works:
            plan = (work.get("params") or {}).get("plan") or {}
            title = str(plan.get("title") or f"Untitled {work['id']}")
            href = _image_href(project_root, gallery_dir, work["path"])
            image = f"<img src=\"{escape(href)}\" alt=\"{escape(title)}\">" if href else ""
            if href:
                image = f"<a href=\"{escape(href)}\">{image}</a>"
            if int(work["id"]) in part_of:
                role = f"part {part_of[int(work['id'])]}"
            else:
                role = f"revision of #{int(work['parent_id'])}" if work.get("parent_id") else work["stage"]
            overall = (work.get("critique") or {}).get("overall")
            details = [f"#{int(work['id'])}", role, str(work.get("status") or "")]
            if overall is not None:
                details.append(f"critique {overall}")
            parts.append(
                f"<figure>{image}<figcaption><strong>{escape(title)}</strong>"
                f"{escape(' · '.join(details))}</figcaption></figure>"
            )
        parts.append("</div>")
    parts.append("</article>")
    return "\n".join(parts)


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def build_gallery(project_root: Path, db: Database) -> Path:
    """Write data/gallery/index.html, series.html and diary.html; return the index path."""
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

    every_series = db.list_series(limit=500)
    if every_series:
        series_body = "\n".join(
            _series_section(series, db.series_artworks(int(series["id"])), project_root, gallery_dir)
            for series in every_series
        )
    else:
        series_body = "<p class=\"empty\">The artist has not started a series yet.</p>"
    _write_atomic(gallery_dir / "series.html", _page("Studio series", series_body))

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

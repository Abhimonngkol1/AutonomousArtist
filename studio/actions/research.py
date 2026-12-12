"""Research an art subject using Wikipedia and store attributed notes.

Research builds on itself: pages already researched are skipped, and each
summary suggests a next topic that is queued for the following research when
the artist does not name one.
"""

import json
from typing import Any

from ..actions.base import ActionResult, StubAction
from ..db import Database
from ..sources.research import summarize_research
from ..sources.wikipedia import AlreadyResearchedError
from .params import ResearchParams

RESEARCH_QUEUE_KEY = "research_queue"
MAX_QUEUED_TOPICS = 5
DEFAULT_TOPIC = "art technique"


def read_research_queue(db: Database) -> list[str]:
    """Topics the artist became curious about, oldest first."""
    try:
        queue = json.loads(db.get_state().get(RESEARCH_QUEUE_KEY) or "[]")
    except json.JSONDecodeError:
        return []
    return [topic for topic in queue if isinstance(topic, str) and topic.strip()]


def _write_queue(db: Database, queue: list[str]) -> None:
    db.set_state(RESEARCH_QUEUE_KEY, json.dumps(queue[-MAX_QUEUED_TOPICS:], ensure_ascii=False))


def _same(first: str, second: str) -> bool:
    return " ".join(first.casefold().split()) == " ".join(second.casefold().split())


class ResearchAction(StubAction):
    name = "research"
    params_model = ResearchParams
    description = (
        "Research an art technique, movement, artist, or concept you have not looked up "
        "before; with no query, follow up a topic an earlier research made you curious about."
    )
    energy_change = -3.0

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        db: Database = ctx["db"]
        queue = read_research_queue(db)
        query = str(params.get("query") or "").strip()
        if not query:
            query = queue[0] if queue else DEFAULT_TOPIC
        if len(query) > 200:
            raise ValueError("Research query must be 200 characters or fewer.")
        # Whatever happens, this topic has now been tried; drop it from the queue.
        remaining = [topic for topic in queue if not _same(topic, query)]
        if remaining != queue:
            _write_queue(db, remaining)

        known = db.research_sources()
        known_titles = [source["title"] for source in known]
        try:
            source = ctx["get_wikipedia_client"]().search(
                query, skip_page_ids={source["source_id"] for source in known}
            )
        except AlreadyResearchedError as error:
            return ActionResult(
                status="skipped",
                summary=(
                    f"Nothing new: every Wikipedia result for '{query}' is a page I "
                    "already researched. Try a more specific or different topic."
                ),
                data={"query": query, "already_researched": error.titles[:5]},
            )
        result = summarize_research(
            source,
            db,
            ctx["memory"],
            ctx["generate_llm"],
            known_titles=known_titles,
            statement=db.latest_statement(),
        )

        queued = None
        next_topic = (result.next_topic or "").strip()
        if next_topic and not any(
            _same(next_topic, title) for title in [*known_titles, source.title, *remaining, query]
        ):
            queued = next_topic
            _write_queue(db, [*remaining, next_topic])

        summary = f"Researched {source.title} using Wikipedia."
        if result.takeaway:
            summary += f" Takeaway: {result.takeaway.strip()[:200]}"
        return ActionResult(
            status="ok",
            summary=summary,
            data={
                "query": query,
                "title": source.title,
                "url": source.url,
                "license": source.license,
                "summary": result.summary,
                "key_points": result.key_points,
                "takeaway": result.takeaway,
                "next_topic_queued": queued,
            },
        )

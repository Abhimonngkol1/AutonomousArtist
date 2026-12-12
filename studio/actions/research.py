"""Research an art subject using Wikipedia and store attributed notes."""

from typing import Any

from ..actions.base import ActionResult, StubAction
from .params import ResearchParams
from ..sources.research import summarize_research


class ResearchAction(StubAction):
    name = "research"
    params_model = ResearchParams
    description = "Research an art technique, movement, or concept."
    energy_change = -3.0

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        query = str(params.get("query") or "art technique").strip()
        if not query:
            raise ValueError("Research query must not be empty.")
        if len(query) > 200:
            raise ValueError("Research query must be 200 characters or fewer.")
        source = ctx["get_wikipedia_client"]().search(query)
        result = summarize_research(
            source,
            ctx["db"],
            ctx["memory"],
            ctx["generate_llm"],
        )
        return ActionResult(
            status="ok",
            summary=f"Researched {source.title} using Wikipedia.",
            data={
                "title": source.title,
                "url": source.url,
                "license": source.license,
                "summary": result.summary,
                "key_points": result.key_points,
            },
        )

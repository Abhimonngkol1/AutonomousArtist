"""Fetch open-access or local inspiration and record its provenance."""

from typing import Any

from ..actions.base import ActionResult, StubAction
from .params import SeekParams


class SeekInspirationAction(StubAction):
    name = "seek_inspiration"
    params_model = SeekParams
    description = "Find an open-access artwork or local inspiration image."
    energy_change = -5.0

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        provider = str(params.get("provider") or "met").lower()
        count = int(params.get("count") or 1)
        query = str(params.get("query") or "painting").strip()
        if len(query) > 200:
            raise ValueError("Inspiration query must be 200 characters or fewer.")
        sources = ctx["get_inspiration_service"]().seek(provider, query, count)
        if not sources:
            return ActionResult(
                status="skipped",
                summary=f"No new inspiration images were found from {provider}.",
                data={"provider": provider, "query": query, "sources": []},
            )
        return ActionResult(
            status="ok",
            summary=f"Saved {len(sources)} inspiration image(s) from {provider}.",
            data={"provider": provider, "query": query, "sources": sources},
            artifacts=[str(source["local_path"]) for source in sources],
        )

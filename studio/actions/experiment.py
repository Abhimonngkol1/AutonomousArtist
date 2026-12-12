"""Create a low-resolution experimental sketch."""

from pathlib import Path
from typing import Any

from ..actions.base import ActionResult, StubAction
from .params import CreationParams
from .artwork_generation import compose_artwork_plan, save_artwork


class ExperimentAction(StubAction):
    name = "experiment"
    params_model = CreationParams
    description = "Create a low-resolution experimental sketch."
    energy_change = -12.0

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        direction = params.get("prompt", "")
        plan = compose_artwork_plan(direction, "sketch", ctx)
        artwork_id, image_path = save_artwork(
            plan,
            direction.strip(),
            "sketch",
            None,
            ctx,
        )
        relative_path = image_path.relative_to(
            Path(ctx["project_root"]).resolve()
        ).as_posix()
        return ActionResult(
            status="ok",
            summary=f"Created sketch {artwork_id}: {plan.title}. Saved {relative_path}.",
            data={
                "artwork_id": artwork_id,
                "stage": "sketch",
                "title": plan.title,
                "artist_note": plan.artist_note,
                "image_size": ctx["image_size"],
                "backend": ctx["image_backend_name"],
            },
            artifacts=[str(image_path)],
        )

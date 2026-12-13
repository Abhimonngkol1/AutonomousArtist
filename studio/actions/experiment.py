"""Create a low-resolution experimental sketch that is new for the studio."""

from pathlib import Path
from typing import Any

from ..actions.base import ActionResult, StubAction
from ..originality import (
    MIN_SKETCH_NOVELTY,
    own_recent_titles,
    pick_canvas_colour,
    pick_challenge,
    plan_novelty,
    recent_work_summaries,
    reject_own_title,
    unused_title,
)
from ..library import take_practice_exercise
from .artwork_generation import compose_artwork_plan, save_artwork
from .params import CreationParams

SKETCH_ATTEMPTS = 3


class ExperimentAction(StubAction):
    name = "experiment"
    params_model = CreationParams
    description = (
        "Create a new experimental sketch, unlike your earlier work, around a random "
        "creative challenge."
    )
    energy_change = -12.0

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        db = ctx["db"]
        direction = params.get("prompt", "")
        # An exercise from the book it is reading comes first: practice makes the
        # reading count. Otherwise a random creative challenge.
        practice = take_practice_exercise(db)
        challenge = (
            f"Practise what you read in {practice['book']}: {practice['exercise']}"
            if practice
            else pick_challenge(db)
        )
        canvas_colour = pick_canvas_colour(db)
        own_titles = own_recent_titles(db)
        measured: dict[str, Any] = {}

        def must_be_new(plan, final_attempt: bool = False):
            if final_attempt:
                # The picture matters more than the name: on the last try a reused
                # title is numbered rather than wasting the whole sketch.
                plan = plan.model_copy(update={"title": unused_title(plan.title, own_titles)})
            reject_own_title(plan.title, own_titles)
            novelty, nearest = plan_novelty(plan, ctx)
            measured["novelty"] = novelty
            if novelty < MIN_SKETCH_NOVELTY and nearest is not None:
                nearest_title = (nearest["params"].get("plan") or {}).get("title") or "untitled"
                raise ValueError(
                    f"this sketch looks too much like your artwork {nearest['id']} "
                    f"'{nearest_title}' (novelty {novelty:.2f}, need {MIN_SKETCH_NOVELTY}); "
                    "change the palette, the shapes, and where they go"
                )
            return plan

        plan = compose_artwork_plan(
            direction,
            "sketch",
            ctx,
            extra_check=must_be_new,
            attempts=SKETCH_ATTEMPTS,
            creative_challenge=challenge,
            recent_own_works=recent_work_summaries(db),
            canvas_colour=canvas_colour,
        )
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
            summary=(
                f"Created sketch {artwork_id}: {plan.title} (challenge: {challenge}). "
                f"Saved {relative_path}."
            ),
            data={
                "artwork_id": artwork_id,
                "stage": "sketch",
                "title": plan.title,
                "artist_note": plan.artist_note,
                "creative_challenge": challenge,
                "practising_reading": practice is not None,
                "canvas_colour": canvas_colour,
                "novelty_before_saving": measured.get("novelty"),
                "image_size": ctx["image_size"],
                "backend": ctx["image_backend_name"],
            },
            artifacts=[str(image_path)],
        )

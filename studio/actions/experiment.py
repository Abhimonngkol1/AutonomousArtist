"""Create a low-resolution experimental sketch that is new for the studio."""

from pathlib import Path
from typing import Any

from ..actions.base import ActionResult, StubAction
from ..originality import (
    MIN_LAST_TRY_NOVELTY,
    MIN_SKETCH_NOVELTY,
    own_recent_titles,
    pick_canvas_colour,
    pick_challenge,
    plan_novelty,
    recent_subjects,
    recent_work_summaries,
    reject_recent_subject,
    own_title,
    unused_title,
)
from ..layouts import pick_layout
from ..library import take_practice_exercise
from ..series import next_series_turn, series_challenge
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
        reading = None
        if practice and practice.get("kind") == "inspiration":
            reading = f"Paint what stayed with you from {practice['book']}: {practice['exercise']}"
        elif practice:
            reading = f"Practise what you read in {practice['book']}: {practice['exercise']}"
        # Open series and free sketches take turns. A caretaker's request always
        # joins an open series (it becomes that series' next part).
        caretaker_request = bool(direction) and not ctx.get("params_from_model", True)
        series = next_series_turn(db, allow_free=not caretaker_request)
        if series is not None:
            challenge = series_challenge(series) + (f" Also: {reading}" if reading else "")
        else:
            challenge = reading or pick_challenge(db)
        canvas_colour = pick_canvas_colour(db)
        layout = pick_layout(db)
        own_titles = own_recent_titles(db)
        own_subjects = recent_subjects(db)
        measured: dict[str, Any] = {}

        def must_be_new(plan, final_attempt: bool = False):
            # Each work starts fresh: a subject painted recently is sent back,
            # unless this is the last try (a repeat beats losing the work).
            if not final_attempt:
                reject_recent_subject(plan.subject, own_subjects)
            # The picture matters more than the name: a reused title is numbered
            # rather than wasting a try (the novelty check guards the picture).
            # A title copied from an earlier work ("Ethereal Fractals Reimagined
            # XXIV") is renamed after the subject, so it says what the picture shows.
            title = own_title(plan.title, plan.subject, own_titles)
            plan = plan.model_copy(update={"title": unused_title(title, own_titles)})
            novelty, nearest = plan_novelty(plan, ctx)
            measured["novelty"] = novelty
            needed = MIN_LAST_TRY_NOVELTY if final_attempt else MIN_SKETCH_NOVELTY
            if novelty < needed and nearest is not None:
                nearest_title = (nearest["params"].get("plan") or {}).get("title") or "untitled"
                raise ValueError(
                    f"this sketch looks too much like your artwork {nearest['id']} "
                    f"'{nearest_title}' (novelty {novelty:.2f}, need {needed}); "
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
            series=series,
            layout=layout,
        )
        artwork_id, image_path = save_artwork(
            plan,
            direction.strip(),
            "sketch",
            None,
            ctx,
            extra_params={"layout": layout},
        )
        if series is not None:
            db.set_artwork_series(artwork_id, int(series["id"]))
        relative_path = image_path.relative_to(
            Path(ctx["project_root"]).resolve()
        ).as_posix()
        part = (
            f" Part {series['works_made'] + 1}/{series['planned']} of series '{series['theme']}'."
            if series is not None
            else ""
        )
        return ActionResult(
            status="ok",
            summary=(
                f"Created sketch {artwork_id}: {plan.title} (challenge: {challenge}).{part} "
                f"Saved {relative_path}."
            ),
            data={
                "artwork_id": artwork_id,
                "stage": "sketch",
                "title": plan.title,
                "artist_note": plan.artist_note,
                "creative_challenge": challenge,
                "practising_reading": practice is not None,
                "series_id": None if series is None else series["id"],
                "canvas_colour": canvas_colour,
                "layout": layout,
                "novelty_before_saving": measured.get("novelty"),
                "image_size": ctx["image_size"],
                "backend": ctx["image_backend_name"],
            },
            artifacts=[str(image_path)],
        )

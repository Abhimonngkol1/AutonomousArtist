"""Refine an existing sketch into a new artwork version."""

from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops
from pydantic import ValidationError

from ..actions.base import ActionResult, StubAction
from ..backends.imagegen import ArtworkPlan
from .params import DevelopParams
from ..layouts import LAYOUTS
from ..series import series_progress
from ..state import StudioState
from .artwork_generation import compose_artwork_plan, plan_changes, save_artwork

MIN_DEVELOP_CHANGES = 3
DEVELOP_ATTEMPTS = 3
# Share of pixels that must visibly change, so a revision is not three thin lines
# on an otherwise identical picture. A pixel counts as changed when any colour
# channel moves by more than PIXEL_TOLERANCE (ignores anti-aliasing noise).
MIN_VISIBLE_CHANGE = 0.05
PIXEL_TOLERANCE = 24


def visible_change(parent_image: Path | bytes, image_bytes: bytes) -> float:
    """Return the fraction of pixels that differ visibly between two images."""
    with Image.open(BytesIO(image_bytes)) as new_image:
        new_rgb = new_image.convert("RGB")
    source = BytesIO(parent_image) if isinstance(parent_image, bytes) else parent_image
    with Image.open(source) as parent_file:
        parent_rgb = parent_file.convert("RGB")
    if parent_rgb.size != new_rgb.size:
        parent_rgb = parent_rgb.resize(new_rgb.size)
    red, green, blue = ImageChops.difference(parent_rgb, new_rgb).split()
    strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    changed = strongest.point(lambda value: 255 if value > PIXEL_TOLERANCE else 0)
    return changed.histogram()[255] / (new_rgb.width * new_rgb.height)


def parent_feedback(parent: dict[str, Any]) -> dict[str, Any] | None:
    """Summarize the parent's critique and decision for the revision prompt."""
    critique = parent.get("critique") or {}
    decision = parent.get("decision") or {}
    if not critique and not decision:
        return None
    scores = critique.get("scores") or {}
    weakest = sorted(scores, key=scores.get)[:2] if scores else []
    return {
        "critique_summary": critique.get("summary"),
        "suggestions": critique.get("suggestions"),
        "a_viewer_did_not_see": critique.get("intent_gap") or None,
        "weakest_areas": weakest,
        "scores": scores,
        "why_it_was_sent_back": decision.get("reasoning"),
    }


class DevelopAction(StubAction):
    name = "develop"
    params_model = DevelopParams
    description = "Refine an existing sketch into a new artwork version."
    energy_change = -12.0

    def preconditions(self, state: StudioState, db) -> tuple[bool, str]:
        if state.energy < abs(self.energy_change):
            return False, "not enough energy to refine artwork"
        if not db.developable_artworks(limit=1):
            return False, "no draft sketch or developed artwork is available"
        return True, "a draft artwork is available to refine"

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        db = ctx["db"]
        requested_id = params.get("artwork_id")
        if requested_id is None:
            candidates = db.developable_artworks(limit=1)
            parent = candidates[0] if candidates else None
        else:
            if (
                isinstance(requested_id, bool)
                or not isinstance(requested_id, int)
                or requested_id < 1
            ):
                raise ValueError("artwork_id must be a positive integer.")
            parent = db.get_artwork(requested_id)
            if (
                parent is None
                or parent["status"] != "draft"
                or parent["stage"] not in {"sketch", "developed"}
                or (parent["decision"] or {}).get("choice", "revise") != "revise"
            ):
                parent = None
        if parent is None and requested_id is not None and ctx.get("params_from_model"):
            # The model's suggestion is advisory: refine the newest eligible draft.
            candidates = db.developable_artworks(limit=1)
            parent = candidates[0] if candidates else None
        if parent is None:
            raise ValueError("No eligible draft artwork was found to develop.")

        project_root: Path = ctx["project_root"].resolve()
        parent_path = (project_root / parent["path"]).resolve()
        try:
            parent_path.relative_to((project_root / "data" / "artworks").resolve())
        except ValueError as error:
            raise ValueError("Parent artwork path is outside the artworks directory.") from error
        if not parent_path.is_file():
            raise FileNotFoundError(f"Parent artwork image is missing: {parent_path}")

        parent_plan = parent["params"].get("plan")
        if not isinstance(parent_plan, dict):
            raise ValueError("Parent artwork has no valid drawing plan.")
        direction = params.get("prompt", "")
        feedback = parent_feedback(parent)

        # The stub renderer paints only the background, so pixels cannot show change.
        measures_pixels = ctx.get("image_backend_name") != "stub"

        # Compare sketches with sketches: with the diffusion painter the saved
        # parent is a painting, but the checks render plans with the fast sketcher.
        sketcher = ctx["get_sketch_renderer"]()
        try:
            parent_sketch: Path | bytes = sketcher.render(
                ArtworkPlan.model_validate(parent_plan), size=ctx["image_size"]
            )
        except (ValidationError, ValueError):
            parent_sketch = parent_path

        def must_differ(plan, final_attempt: bool = False) -> None:
            changes = plan_changes(parent_plan, plan)
            if changes < MIN_DEVELOP_CHANGES:
                raise ValueError(
                    f"the revision changes only {changes} operation(s) from the parent; "
                    f"change or add at least {MIN_DEVELOP_CHANGES} so the improvement is visible"
                )
            if not measures_pixels:
                return
            rendered = sketcher.render(plan, size=ctx["image_size"])
            changed = visible_change(parent_sketch, rendered)
            if changed < MIN_VISIBLE_CHANGE:
                raise ValueError(
                    f"only {changed:.1%} of the picture changed; a revision must visibly change "
                    f"at least {MIN_VISIBLE_CHANGE:.0%}: recolour the background or large "
                    "shapes, add or move big filled shapes, not just thin lines"
                )

        layout = parent["params"].get("layout")
        layout = layout if layout in LAYOUTS else None
        # A revision stays in its parent's series while that series is open.
        series = series_progress(db, parent.get("series_id"))
        series_id = parent.get("series_id")
        def revise(attempts: int, add_to_parent: bool, previous_rejection: str | None = None):
            return compose_artwork_plan(
                direction,
                "developed",
                ctx,
                parent_plan=parent_plan,
                parent_feedback=feedback,
                series=series,
                layout=layout,
                extra_check=must_differ,
                attempts=attempts,
                add_to_parent=add_to_parent,
                previous_rejection=previous_rejection,
            )

        # A small model asked to rewrite the whole drawing often hands the parent
        # back unchanged. After one such try it is asked only for the shapes it
        # adds, which are painted over the parent, so "no change" cannot happen.
        added_to_parent = False
        try:
            plan = revise(1, add_to_parent=False)
        except ValueError as first_error:
            try:
                plan = revise(
                    DEVELOP_ATTEMPTS - 1, add_to_parent=True, previous_rejection=str(first_error)
                )
            except ValueError as error:
                raise ValueError(
                    f"All {DEVELOP_ATTEMPTS} revisions were rejected: try 1: {first_error} | "
                    f"then, adding to the parent: {error}"
                ) from error
            added_to_parent = True
        changes = plan_changes(parent_plan, plan)
        changed_share = (
            visible_change(parent_sketch, sketcher.render(plan, size=ctx["image_size"]))
            if measures_pixels
            else None
        )
        artwork_id, image_path = save_artwork(
            plan,
            direction.strip() or f"Refinement of artwork {parent['id']}",
            "developed",
            int(parent["id"]),
            ctx,
            extra_params={"layout": layout} if layout else None,
        )
        if series_id is not None:
            # A revision stays in its parent's series.
            db.set_artwork_series(artwork_id, int(series_id))
        superseded = (parent.get("decision") or {}).get("choice") == "revise"
        if superseded:
            # The revision replaces its parent in the workflow; the parent stays on
            # disk and in the lineage but is no longer an active draft.
            db.set_artwork_status(int(parent["id"]), "archived")
        relative_path = image_path.relative_to(project_root).as_posix()
        return ActionResult(
            status="ok",
            summary=(
                f"Created refined artwork {artwork_id} from {parent['id']}: "
                f"{plan.title} ({changes} changes"
                f"{', addressing the critique' if feedback else ''}). Saved {relative_path}."
            ),
            data={
                "artwork_id": artwork_id,
                "parent_id": int(parent["id"]),
                "parent_archived_as_revised": superseded,
                "changes_from_parent": changes,
                "visible_change": None if changed_share is None else round(changed_share, 3),
                "added_to_parent": added_to_parent,
                "addressed_feedback": feedback,
                "stage": "developed",
                "series_id": series_id,
                "title": plan.title,
                "artist_note": plan.artist_note,
                "image_size": ctx["image_size"],
                "backend": ctx["image_backend_name"],
            },
            artifacts=[str(image_path)],
        )

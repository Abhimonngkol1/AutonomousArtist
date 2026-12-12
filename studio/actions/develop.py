"""Refine an existing sketch into a new artwork version."""

from pathlib import Path
from typing import Any

from ..actions.base import ActionResult, StubAction
from .params import DevelopParams
from ..state import StudioState
from .artwork_generation import compose_artwork_plan, plan_changes, save_artwork

MIN_DEVELOP_CHANGES = 3
DEVELOP_ATTEMPTS = 3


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

        def must_differ(plan) -> None:
            changes = plan_changes(parent_plan, plan)
            if changes < MIN_DEVELOP_CHANGES:
                raise ValueError(
                    f"the revision changes only {changes} operation(s) from the parent; "
                    f"change or add at least {MIN_DEVELOP_CHANGES} so the improvement is visible"
                )

        plan = compose_artwork_plan(
            direction,
            "developed",
            ctx,
            parent_plan=parent_plan,
            parent_feedback=feedback,
            extra_check=must_differ,
            attempts=DEVELOP_ATTEMPTS,
        )
        changes = plan_changes(parent_plan, plan)
        artwork_id, image_path = save_artwork(
            plan,
            direction.strip() or f"Refinement of artwork {parent['id']}",
            "developed",
            int(parent["id"]),
            ctx,
        )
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
                "addressed_feedback": feedback,
                "stage": "developed",
                "title": plan.title,
                "artist_note": plan.artist_note,
                "image_size": ctx["image_size"],
                "backend": ctx["image_backend_name"],
            },
            artifacts=[str(image_path)],
        )

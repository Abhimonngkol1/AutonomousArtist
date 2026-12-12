"""Analyze and remember one saved source artwork."""

from pathlib import Path
from typing import Any

from ..actions.base import ActionResult, StubAction
from .params import StudyParams
from ..state import StudioState


class StudyArtworkAction(StubAction):
    name = "study_artwork"
    params_model = StudyParams
    description = "Study a saved artwork and record visual observations."
    energy_change = -4.0

    def preconditions(self, state: StudioState, db) -> tuple[bool, str]:
        if not db.unstudied_sources(limit=1):
            return False, "no saved source images are waiting to be studied"
        return True, "an unstudied source image is available"

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        db = ctx["db"]
        project_root: Path = ctx["project_root"]
        requested_id = params.get("source_id")
        if requested_id is None:
            candidates = db.unstudied_sources(limit=1)
            source = candidates[0] if candidates else None
        else:
            source = db.get_source(int(requested_id))
            if source and db.get_study(int(requested_id)):
                source = None
        if source is None or not source.get("local_path"):
            return ActionResult(
                status="skipped",
                summary="No unstudied local source image is available.",
            )

        image_path = (project_root / source["local_path"]).resolve()
        try:
            image_path.relative_to((project_root / "data").resolve())
        except ValueError as error:
            raise ValueError("Saved source image path is outside the studio data folder.") from error
        if not image_path.is_file():
            raise FileNotFoundError(f"Saved source image is missing: {image_path}")

        notes = ctx["analyze_image"](image_path, source)
        embedder = ctx["get_image_embedder"]()
        embedding = embedder.embed(image_path)
        notes_dict = notes.model_dump()
        metadata = {
            "source_id": str(source["id"]),
            "provider": source["provider"],
            "title": source["title"],
            "url": source["url"],
            "license": source["license"],
        }
        db.add_study(
            int(source["id"]),
            notes_dict,
            embedding,
            embedder.model_name,
        )
        ctx["store_image_embedding"](
            int(source["id"]),
            embedding,
            embedder.model_name,
            metadata,
        )
        ctx["memory"].add(
            (
                f"Study of {source['title']}: composition—{notes.composition}; "
                f"palette—{notes.palette}; technique—{notes.technique}; "
                f"mood—{notes.mood}; learn—{notes.what_i_could_learn}"
            ),
            {"source": "artwork_study", **metadata},
        )
        return ActionResult(
            status="ok",
            summary=f"Studied {source['title']} and stored observations and image features.",
            data={
                "source": metadata,
                "notes": notes_dict,
                "embedding_model": embedder.model_name,
                "embedding_dimensions": len(embedding),
            },
            artifacts=[str(image_path)],
        )

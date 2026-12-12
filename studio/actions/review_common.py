"""Helpers shared by the critique, decide, and publish actions."""

from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from ..db import Database

MAX_RESPONSE_CHARS = 16_000
ModelT = TypeVar("ModelT", bound=BaseModel)


def select_artwork(
    params: dict[str, Any],
    db: Database,
    candidates: Callable[[int], list[dict[str, Any]]],
    purpose: str,
    strict: bool = True,
) -> dict[str, Any]:
    """Pick the requested artwork if it is eligible, otherwise the newest candidate.

    ``candidates`` is a Database query such as ``db.uncritiqued_artworks``; a
    requested ``artwork_id`` must appear among its results so a model cannot push
    an ineligible work through a step. With ``strict`` (an ID you chose yourself)
    an ineligible ID is an error; otherwise (the model's suggestion) it falls back
    to the newest eligible work, the way other model-written params do.
    """
    requested_id = params.get("artwork_id")
    if requested_id is None:
        eligible = candidates(1)
        if not eligible:
            raise ValueError(f"No artwork is waiting to be {purpose}.")
        return eligible[0]
    if isinstance(requested_id, bool) or not isinstance(requested_id, int) or requested_id < 1:
        raise ValueError("artwork_id must be a positive integer.")
    for artwork in candidates(500):
        if int(artwork["id"]) == requested_id:
            return artwork
    if not strict:
        return select_artwork({}, db, candidates, purpose)
    raise ValueError(f"Artwork {requested_id} is not eligible to be {purpose}.")


def resolve_artwork_image(project_root: Path, relative_path: str) -> Path:
    """Resolve a stored artwork path and require it to be a file under data/artworks."""
    root = project_root.resolve()
    image_path = (root / relative_path).resolve()
    try:
        image_path.relative_to((root / "data" / "artworks").resolve())
    except ValueError as error:
        raise ValueError("Artwork path is outside the artworks directory.") from error
    if not image_path.is_file():
        raise FileNotFoundError(f"Artwork image is missing: {image_path}")
    return image_path


def request_validated_json(
    generate_llm: Callable[[dict[str, Any]], str],
    request: dict[str, Any],
    model: type[ModelT],
    attempts: int = 2,
    extra_check: Callable[[ModelT], None] | None = None,
) -> ModelT:
    """Ask the LLM for JSON matching ``model``; retry with a correction note, then raise.

    ``extra_check`` may raise ValueError to reject a schema-valid but disallowed answer.
    """
    last_error = "The model returned an invalid response."
    for attempt in range(attempts):
        current = dict(request)
        if attempt:
            current["user_prompt"] = (
                str(request.get("user_prompt", ""))
                + "\nThe previous response failed validation: "
                + last_error[:300]
                + "\nReturn a corrected JSON object only."
            )
        raw = generate_llm(current)
        if not isinstance(raw, str):
            last_error = "The response must be text."
            continue
        if len(raw) > MAX_RESPONSE_CHARS:
            last_error = "The response exceeded the size limit."
            continue
        try:
            output = model.model_validate_json(raw)
            if extra_check is not None:
                extra_check(output)
            return output
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}"
                for issue in error.errors(include_input=False)[:8]
            )
            last_error = f"schema validation failed: {details}"
        except ValueError as error:
            last_error = str(error)[:500]
    raise ValueError(f"{request.get('task', 'LLM')} response invalid after {attempts} attempts: {last_error}")

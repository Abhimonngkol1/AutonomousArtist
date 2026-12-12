"""Declared parameters for each action.

The LLM sees these names and descriptions in its prompt, and the scheduler
validates its params against them before running an action: numbers sent as
text are converted, unknown keys are dropped, and common synonyms are accepted.
"""

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class ActionParams(BaseModel):
    """Base for action params: ignore unknown keys, strip whitespace."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class NoParams(ActionParams):
    """The action takes no params."""


def _text(description: str, max_length: int, *aliases: str) -> Any:
    return Field(
        default=None,
        min_length=1,
        max_length=max_length,
        description=description,
        validation_alias=AliasChoices(*aliases) if aliases else None,
    )


def _artwork_id(description: str) -> Any:
    return Field(
        default=None,
        ge=1,
        description=description,
        validation_alias=AliasChoices("artwork_id", "id", "artwork"),
    )


class CreationParams(ActionParams):
    prompt: str | None = _text(
        "optional: your own idea for this work in your own words (subject, mood, colours); "
        "draw on your studies and memories rather than repeating earlier titles",
        1000,
        "prompt", "direction", "description", "idea",
    )


class DevelopParams(CreationParams):
    artwork_id: int | None = _artwork_id("optional ID of a draft to refine; default newest")


class ArtworkParams(ActionParams):
    artwork_id: int | None = _artwork_id("optional artwork ID; default the newest eligible work")


class ResearchParams(ActionParams):
    query: str | None = _text(
        "a short search topic of one to five words naming one specific technique, "
        "movement, artist, or concept you have not researched yet; leave it out to "
        "follow up a topic from research_topics_to_explore_next",
        80,
        "query", "topic", "technique", "concept", "subject", "movement",
    )


class SeekParams(ActionParams):
    query: str | None = _text(
        "what kind of artwork you want to look at in the museum (subject, theme, or medium)",
        200,
        "query", "topic", "subject", "theme",
    )
    provider: Literal["met", "cma", "artic", "local"] | None = Field(
        default=None,
        description="met (Metropolitan Museum) or cma (Cleveland Museum of Art); "
        "default picks one; local uses your own folder",
    )
    count: int | None = Field(default=None, ge=1, le=3, description="1-3 images; default 1")


class StudyParams(ActionParams):
    source_id: int | None = Field(
        default=None,
        ge=1,
        description="optional saved source image ID; default the oldest unstudied",
        validation_alias=AliasChoices("source_id", "id", "source"),
    )


def describe_params(model: type[ActionParams]) -> dict[str, str]:
    """Return {param name: description} for the decision prompt."""
    return {
        name: field.description or ""
        for name, field in model.model_fields.items()
    }


def parse_params(model: type[ActionParams], raw: dict[str, Any]) -> dict[str, Any]:
    """Validate params against a model and drop unset values.

    Raises pydantic.ValidationError when a declared param has an unusable value.
    """
    if model is NoParams:
        return {}
    lowered = {str(key).lower(): value for key, value in raw.items()}
    if isinstance(lowered.get("provider"), str):
        lowered["provider"] = lowered["provider"].strip().lower()
    return model.model_validate(lowered).model_dump(exclude_none=True)

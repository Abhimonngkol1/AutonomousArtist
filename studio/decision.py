"""Strict decision parsing and validation."""

from typing import Any
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .backends.llm import LLMBackend


class DecisionOutput(BaseModel):
    """Validated action decision returned by an LLM backend."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1)
    reasoning: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    expected_next: str | None = None

    @field_validator("reasoning")
    @classmethod
    def validate_reasoning_sentences(cls, reasoning: str) -> str:
        sentences = [
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", reasoning.strip())
            if sentence
        ]
        if not 1 <= len(sentences) <= 3:
            raise ValueError("reasoning must contain between 1 and 3 sentences")
        return reasoning


def decision_schema(allowed_names: list[str]) -> dict[str, Any]:
    """JSON schema for a decision whose action must be one of the allowed names."""
    schema = DecisionOutput.model_json_schema()
    schema["properties"]["action"]["enum"] = list(allowed_names)
    return schema


class DecisionEngine:
    """Retry invalid LLM output, then safely fall back to rest."""

    def __init__(self, backend: LLMBackend, max_retries: int = 2):
        self.backend = backend
        self.max_retries = max_retries

    def choose(
        self,
        context: dict[str, Any],
        allowed_names: set[str],
        call_budget: int,
    ) -> tuple[DecisionOutput, int, str | None]:
        """Choose an allowed action and return the call count and validation error."""
        attempts = min(self.max_retries + 1, call_budget)
        errors: list[str] = []
        for _ in range(attempts):
            try:
                output = DecisionOutput.model_validate_json(self.backend.generate(context))
                if output.action not in allowed_names:
                    raise ValueError(f"Action {output.action!r} is not in the allowed list")
                return output, len(errors) + 1, None
            except (ValidationError, ValueError, TypeError) as error:
                errors.append(str(error))
            except Exception as error:
                errors.append(f"LLM backend error: {error}")
        return (
            DecisionOutput(
                action="rest",
                reasoning="The decision was invalid; resting is the safe fallback.",
                params={},
                expected_next=None,
            ),
            len(errors),
            "; ".join(errors) or "No LLM calls were available.",
        )

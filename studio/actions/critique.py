"""Artwork critique action stub."""

from .base import StubAction


class CritiqueAction(StubAction):
    name = "critique"
    description = "Critique an artwork against the studio's rubric."
    energy_change = -4.0

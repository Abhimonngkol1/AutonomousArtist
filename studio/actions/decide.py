"""Artwork decision action stub."""

from .base import StubAction


class DecideAction(StubAction):
    name = "decide"
    description = "Choose whether a critiqued work should be revised or kept."
    energy_change = -2.0

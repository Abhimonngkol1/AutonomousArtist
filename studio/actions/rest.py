"""Rest action stub."""

from .base import StubAction


class RestAction(StubAction):
    name = "rest"
    description = "Rest, recover energy, and record a quiet tick."
    energy_change = 25.0

"""Artwork publishing action stub."""

from .base import StubAction


class PublishAction(StubAction):
    name = "publish"
    description = "Publish an approved work to the local gallery."
    energy_change = -3.0

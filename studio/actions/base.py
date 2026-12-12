"""Shared result type and behavior for Phase 0 action stubs."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..db import Database
from .params import ActionParams, NoParams
from ..state import StudioState


@dataclass
class ActionResult:
    """Normalized result returned by every action."""

    status: str
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
            "artifacts": self.artifacts,
            "cost": self.cost,
        }


class StubAction:
    """Base implementation for a menu action before its real phase is built."""

    name = "action"
    description = "Run a stub action."
    energy_change = -2.0
    params_model: type[ActionParams] = NoParams

    def preconditions(self, state: StudioState, db: Database) -> tuple[bool, str]:
        """Return whether this stub action can run."""
        return True, "ready"

    def run(self, params: dict[str, Any], ctx: dict[str, Any]) -> ActionResult:
        """Return a fake successful result without external side effects."""
        return ActionResult(
            status="ok",
            summary=f"{self.name} completed using the Phase 0 stub.",
            data={"stub": True, "params": params},
            artifacts=[],
            cost=0.0,
        )

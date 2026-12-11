"""Typed view of the persistent studio state."""

from dataclasses import dataclass

from .db import Database


@dataclass(frozen=True)
class StudioState:
    """Current energy and project focus."""

    energy: float
    active_project_id: str | None
    mood: str

    @classmethod
    def load(cls, db: Database) -> "StudioState":
        """Load state values from SQLite."""
        raw = db.get_state()
        return cls(
            energy=float(raw.get("energy", "100")),
            active_project_id=raw.get("active_project_id") or None,
            mood=raw.get("mood", "curious"),
        )

    def update_energy(self, db: Database, change: float) -> float:
        """Adjust energy within the range 0-100 and persist it."""
        energy = min(100.0, max(0.0, self.energy + change))
        db.set_state("energy", str(energy))
        return energy

"""Boredom: repeating an action makes it stale, so variety pays.

Every recent choice of an action adds to the artist's boredom with it, and the
contribution fades with each later tick (``decay`` per tick, over ``window``
ticks). Boredom is normalised to 0-1, where 1 means the action filled the whole
window, so it measures how much of the artist's recent time went to one thing.
With the defaults (decay 0.85, window 10, limit 0.45), as seen when choosing:

- done once just now: 0.19; twice in a row: 0.35 (allowed, costs energy)
- three times in a row: 0.48 (blocked)
- every other tick, e.g. research, critique, research, critique: 0.46 (blocked)
- every third tick: 0.27 (allowed, costs energy)

Effects (see the scheduler): a bored action costs extra energy, an action not
done recently gives a small energy bonus, boredom sets the mood, the artist is
told its boredom when choosing, and past ``limit`` it is not offered the action.
Resting is exempt: it is how the artist recovers.

Fruitless attempts are frustrating: an action that failed or was skipped (e.g.
research that found nothing new) counts ``FRUITLESS_WEIGHT`` times, so the artist
cannot circle a dead end just under the limit.
"""

from dataclasses import dataclass

EXEMPT_ACTIONS = frozenset({"rest"})
FRUITLESS_WEIGHT = 2.0


@dataclass(frozen=True)
class BoredomReport:
    """Boredom per action (0-1) for actions chosen within the window."""

    levels: dict[str, float]

    def of(self, action: str) -> float:
        return 0.0 if action in EXEMPT_ACTIONS else self.levels.get(action, 0.0)

    def most_bored(self) -> tuple[str, float] | None:
        candidates = [
            (name, level) for name, level in self.levels.items() if name not in EXEMPT_ACTIONS
        ]
        return max(candidates, key=lambda item: item[1]) if candidates else None


def boredom_levels(
    history: list[str] | list[tuple[str, float]], decay: float, window: int
) -> BoredomReport:
    """Compute boredom from performed actions, oldest first.

    Entries are action names, or (name, weight) pairs where fruitless attempts
    weigh more. Levels are capped at 1.
    """
    if decay <= 0 or window < 1 or not history:
        return BoredomReport({})
    ceiling = sum(decay**age for age in range(window))
    totals: dict[str, float] = {}
    for age, entry in enumerate(reversed(history[-window:])):
        name, weight = (entry, 1.0) if isinstance(entry, str) else entry
        totals[name] = totals.get(name, 0.0) + weight * decay**age
    return BoredomReport(
        {name: round(min(1.0, total / ceiling), 3) for name, total in totals.items()}
    )


def mood_for(report: BoredomReport, energy: float, low_energy: float, restless_at: float) -> str:
    """Describe the artist's mood from its energy and boredom."""
    if energy < low_energy:
        return "tired"
    top = report.most_bored()
    if top is not None and top[1] >= restless_at:
        return f"restless (bored of {top[0]})"
    return "curious"

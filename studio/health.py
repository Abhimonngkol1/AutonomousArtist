"""How the studio is doing lately: which actions keep failing or being skipped.

The watchdog (Claude Code, run on a schedule) reads this report to decide what
to fix in the code and what to ask you about. It only reads the event log.
"""

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .db import Database

# An action is a problem when it fails at least this often in the window...
ERRORS_FLAGGED = 1
# ...or is skipped at least this many times and for at least this share of its runs.
SKIPS_FLAGGED = 3
SKIP_SHARE_FLAGGED = 0.5


def _reason(event: dict[str, Any]) -> str:
    """The one line that says why: the exception's last line, or the summary."""
    error = (event.get("error") or "").strip()
    if error:
        return error.splitlines()[-1][:600]
    return str((event.get("result") or {}).get("summary") or "")[:600]


def _minutes_since(timestamp: str | None) -> float | None:
    if not timestamp:
        return None
    try:
        then = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return round((datetime.now(timezone.utc) - then).total_seconds() / 60, 1)


def health_report(db: Database, events: int = 100) -> dict[str, Any]:
    """Counts per action over the last ``events`` events, and the actions in trouble."""
    recent = db.last_events(events)
    counts: dict[str, Counter] = {}
    for event in recent:
        counts.setdefault(event["action"], Counter())[event["status"]] += 1
    problems = []
    for action, tally in sorted(counts.items()):
        runs = sum(tally.values())
        errors, skips = tally["error"], tally["skipped"]
        flagged = errors >= ERRORS_FLAGGED or (
            skips >= SKIPS_FLAGGED and skips / runs >= SKIP_SHARE_FLAGGED
        )
        if not flagged:
            continue
        bad = [e for e in recent if e["action"] == action and e["status"] in ("error", "skipped")]
        reasons = Counter(_reason(e) for e in bad)
        problems.append(
            {
                "action": action,
                "runs": runs,
                "errors": errors,
                "skipped": skips,
                "latest_event_id": bad[-1]["id"],
                "latest_reason": _reason(bad[-1]),
                "most_common_reason": reasons.most_common(1)[0][0],
            }
        )
    last = recent[-1] if recent else None
    open_system = [r for r in db.list_requests("open") if r.get("kind") == "system"]
    return {
        "events_checked": len(recent),
        "first_event_id": recent[0]["id"] if recent else None,
        "last_event_id": last["id"] if last else None,
        "minutes_since_last_event": _minutes_since(last["ts"]) if last else None,
        "per_action": {action: dict(tally) for action, tally in sorted(counts.items())},
        "problems": problems,
        "open_system_requests": [{"id": r["id"], "ask": r["ask"]} for r in open_system],
    }

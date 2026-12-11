"""Human-readable and JSON-lines tick logging."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StudioLogger:
    """Write structured JSON lines and concise console messages."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "logs" / "studio.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def tick(
        self,
        tick_id: int,
        action: str,
        status: str,
        summary: str,
        error: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tick_id": tick_id,
            "action": action,
            "status": status,
            "summary": summary,
        }
        if error:
            entry["error"] = error
        with self.path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"[tick {tick_id}] action={action} status={status}: {summary}")

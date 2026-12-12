"""Background execution for the control panel: one job at a time, plus a loop."""

import random
import threading
import time
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from ..safety import stop_file_exists


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BusyError(RuntimeError):
    """Raised when a job is submitted while another one is running."""


class JobRunner:
    """Runs one job at a time in a worker thread and remembers recent jobs.

    A job is a callable returning a JSON-serializable dict. Model calls can take
    minutes, so the HTTP request returns immediately and the page polls.
    """

    def __init__(self, history: int = 20):
        self._lock = threading.Lock()
        self._current: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._history_size = history
        self._next_id = 1

    def busy(self) -> bool:
        with self._lock:
            return self._current is not None

    def submit(self, label: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Start ``fn`` in the background, or raise BusyError if a job is running."""
        with self._lock:
            if self._current is not None:
                raise BusyError(f"Busy with: {self._current['label']}")
            job = {
                "id": self._next_id,
                "label": label,
                "state": "running",
                "started_at": _now(),
                "started_monotonic": time.monotonic(),
            }
            self._next_id += 1
            self._current = job
        threading.Thread(target=self._run, args=(job, fn), daemon=True).start()
        return self._public(job)

    def run_inline(self, label: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run ``fn`` on the calling thread under the same one-at-a-time rule."""
        with self._lock:
            if self._current is not None:
                raise BusyError(f"Busy with: {self._current['label']}")
            job = {
                "id": self._next_id,
                "label": label,
                "state": "running",
                "started_at": _now(),
                "started_monotonic": time.monotonic(),
            }
            self._next_id += 1
            self._current = job
        self._run(job, fn)
        return self._public(job)

    def _run(self, job: dict[str, Any], fn: Callable[[], dict[str, Any]]) -> None:
        try:
            job["result"] = fn()
            job["state"] = "done"
        except Exception as error:  # noqa: BLE001 - shown to the user in the panel
            job["state"] = "error"
            job["error"] = f"{type(error).__name__}: {error}"
            job["traceback"] = traceback.format_exc()
        job["ended_at"] = _now()
        job["seconds"] = round(time.monotonic() - job["started_monotonic"], 1)
        with self._lock:
            self._current = None
            self._history.insert(0, job)
            del self._history[self._history_size:]

    @staticmethod
    def _public(job: dict[str, Any]) -> dict[str, Any]:
        public = {k: v for k, v in job.items() if k != "started_monotonic"}
        if job.get("state") == "running":
            public["seconds"] = round(time.monotonic() - job["started_monotonic"], 1)
        return public

    def snapshot(self) -> dict[str, Any]:
        """Return the running job (if any) and recent finished jobs."""
        with self._lock:
            current = self._public(self._current) if self._current else None
            history = [self._public(job) for job in self._history]
        return {"current": current, "history": history}


class LoopRunner:
    """Runs unforced ticks repeatedly until stopped, honouring the STOP file."""

    def __init__(
        self,
        jobs: JobRunner,
        tick: Callable[[], dict[str, Any]],
        project_root_check: Callable[[], bool],
    ):
        self._jobs = jobs
        self._tick = tick
        self._stop_file_present = project_root_check
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.interval_minutes: tuple[float, float] = (0.0, 0.0)
        self.ticks_run = 0
        self.last_error: str | None = None
        self.next_tick_at: float | None = None
        self.stopped_reason: str | None = None

    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self, min_minutes: float, max_minutes: float) -> None:
        if min_minutes < 0 or max_minutes < min_minutes:
            raise ValueError("Interval must satisfy 0 <= min <= max.")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise BusyError("The loop is already running.")
            self._stop.clear()
            self.interval_minutes = (min_minutes, max_minutes)
            self.ticks_run = 0
            self.last_error = None
            self.stopped_reason = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self, reason: str = "stopped from the control panel") -> None:
        self.stopped_reason = reason
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _loop(self) -> None:
        rng = random.Random()
        while not self._stop.is_set():
            if self._stop_file_present():
                self.stopped_reason = "STOP file found in the project folder"
                break
            self.next_tick_at = None
            try:
                self._jobs.run_inline("Autonomous tick", self._tick)
                self.ticks_run += 1
            except BusyError:
                pass  # a manual job is running; try again after the wait
            except Exception as error:  # noqa: BLE001 - shown in the panel
                self.last_error = f"{type(error).__name__}: {error}"
            low, high = self.interval_minutes
            wait_seconds = rng.uniform(low, high) * 60
            self.next_tick_at = time.time() + wait_seconds
            if self._stop.wait(max(wait_seconds, 1.0)):
                break
        self.next_tick_at = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running(),
            "interval_minutes": list(self.interval_minutes),
            "ticks_run": self.ticks_run,
            "next_tick_at": self.next_tick_at,
            "last_error": self.last_error,
            "stopped_reason": self.stopped_reason,
        }


def stop_file_checker(project_root) -> Callable[[], bool]:
    """Return a callable that reports whether the project's STOP file exists."""
    return lambda: stop_file_exists(project_root)

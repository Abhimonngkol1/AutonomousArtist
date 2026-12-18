"""Local control panel: a JSON API over the studio plus a static single-page UI.

Served by the standard library on 127.0.0.1 only. Requests with an unexpected
Host header are refused (DNS rebinding), and every POST needs the
``X-Studio-UI: 1`` header with a JSON body, which other websites cannot send.
"""

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from pydantic import ValidationError

from ..actions.research import read_research_queue
from ..library import reading_status
from ..layouts import LAYOUTS
from ..progress import progress_report
from ..series import open_series_progress
from ..db import REQUEST_STATUSES
from ..backends.llm import StubLLM, create_llm_backend
from ..cli import collect_doctor_checks, review_pending
from ..config import load_config
from ..db import Database
from ..gallery import build_gallery
from ..memory.consolidate import consolidate
from ..memory.diary import Diary
from ..memory.semantic import create_memory
from ..safety import remaining_cap, stop_file_exists
from ..scheduler import Scheduler
from .jobs import BusyError, JobRunner, LoopRunner, stop_file_checker

STATIC_DIR = Path(__file__).resolve().parent / "static"
SERVED_DATA_DIRS = ("data/artworks", "data/sources", "data/gallery", "data/inspiration")
SERVED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".html"}
MAX_BODY_BYTES = 64 * 1024


class NotFound(Exception):
    """Raised for unknown routes or missing records."""


class StudioApp:
    """Studio operations exposed to the control panel."""

    def __init__(self, config_path: Path):
        self.config_path = config_path.resolve()
        self.project_root = self.config_path.parent
        self.jobs = JobRunner()
        self.loop = LoopRunner(
            self.jobs,
            self._tick_job(None, None, False, trigger="ui-loop"),
            stop_file_checker(self.project_root),
        )

    # -- helpers ---------------------------------------------------------
    def _scheduler(self, real_llm: bool = False) -> Scheduler:
        """Build a scheduler from the current config file (edits apply immediately)."""
        config, _ = load_config(self.config_path)
        llm = create_llm_backend(config.backends) if real_llm else StubLLM()
        scheduler = Scheduler(
            config,
            self.project_root,
            db=Database(self.project_root / "data" / "studio.db"),
            llm=llm,
        )
        scheduler.initialize()
        return scheduler

    def file_url(self, relative_path: str | None) -> str | None:
        """Return a /files URL for a project-relative data file, if it is servable."""
        if not relative_path:
            return None
        return "/files/" + quote(Path(relative_path).as_posix())

    def resolve_file(self, relative: str) -> Path:
        """Resolve a /files path; only images and gallery pages under data/ are served."""
        root = self.project_root.resolve()
        target = (root / relative).resolve()
        if target.suffix.lower() not in SERVED_SUFFIXES or not target.is_file():
            raise NotFound(relative)
        for allowed in SERVED_DATA_DIRS:
            try:
                target.relative_to((root / allowed).resolve())
                return target
            except ValueError:
                continue
        raise NotFound(relative)

    def _tick_job(
        self,
        action: str | None,
        params: dict[str, Any] | None,
        dry_run: bool,
        trigger: str = "ui",
    ):
        def run() -> dict[str, Any]:
            scheduler = self._scheduler(real_llm=True)
            tick_id = scheduler.run_tick(
                force_action=action,
                dry_run=dry_run,
                trigger=trigger,
                action_params=params,
            )
            if tick_id is None:
                return {"tick_id": None, "summary": "STOP file found; no tick was run."}
            events = [
                self._event_view(event)
                for event in scheduler.db.last_events(10)
                if event["tick_id"] == tick_id
            ]
            return {"tick_id": tick_id, "events": events}

        return run

    @staticmethod
    def _event_view(event: dict[str, Any]) -> dict[str, Any]:
        result = event.get("result") or {}
        return {
            "id": event["id"],
            "tick_id": event["tick_id"],
            "ts": event["ts"],
            "action": event["action"],
            "status": event["status"],
            "summary": result.get("summary", ""),
            "reasoning": result.get("reasoning", ""),
            "params": event.get("params") or {},
            "params_error": result.get("params_error"),
            "decision_error": result.get("decision_error"),
            "retrieved_memories": result.get("retrieved_memories") or [],
            "data": result.get("data") or {},
            "error": event.get("error"),
        }

    def _artwork_view(self, artwork: dict[str, Any], db: Database) -> dict[str, Any]:
        plan = artwork["params"].get("plan") or {}
        publication = artwork.get("publication") or {}
        return {
            "id": artwork["id"],
            "parent_id": artwork["parent_id"],
            "stage": artwork["stage"],
            "status": artwork["status"],
            "created_at": artwork["created_at"],
            "title": publication.get("title") or plan.get("title") or f"Untitled {artwork['id']}",
            "artist_note": publication.get("artist_note") or plan.get("artist_note", ""),
            "composition": plan.get("composition", ""),
            "prompt": artwork.get("prompt") or "",
            "image_url": self.file_url(artwork["path"]),
            "sketch_url": self.file_url((artwork.get("params") or {}).get("sketch_path")),
            "critique": artwork.get("critique"),
            "caretaker_rating": artwork.get("caretaker_rating"),
            "caretaker_comment": artwork.get("caretaker_comment"),
            "decision": artwork.get("decision"),
            "publication": artwork.get("publication"),
            "lineage": [
                {"id": item["id"], "stage": item["stage"], "image_url": self.file_url(item["path"])}
                for item in db.artwork_lineage(int(artwork["id"]))
            ],
        }

    # -- read endpoints --------------------------------------------------
    def status(self) -> dict[str, Any]:
        scheduler = self._scheduler()
        config, db = scheduler.config, scheduler.db
        state = db.get_state()
        caps = []
        for name, limit in sorted(config.safety.daily_caps.items()):
            remaining = remaining_cap(db, config, name)
            caps.append({"name": name, "used": limit - (remaining or 0), "limit": limit})
        backends = config.backends
        return {
            "energy": float(state.get("energy", "100")),
            "mood": state.get("mood", "curious"),
            "queued_action": json.loads(state["queued_action"]) if state.get("queued_action") else None,
            "low_energy_threshold": config.scheduler.low_energy_threshold,
            "caps": caps,
            "artwork_counts": db.artwork_counts(),
            "statement": db.latest_statement(),
            "boredom": {
                "levels": dict(
                    sorted(scheduler.boredom().levels.items(), key=lambda item: -item[1])
                ),
                "limit": config.behaviour.boredom_limit,
                "enabled": bool(config.behaviour.boredom_decay),
            },
            "research_queue": read_research_queue(db),
            "reading": reading_status(db),
            "series": open_series_progress(db),
            "last_series": next(
                ({"theme": x["theme"], "status": x["status"], "reflection": x["reflection"]}
                 for x in db.list_series(limit=1) if x["status"] != "open"),
                None,
            ),
            "open_requests": len(db.list_requests("open")),
            "backends": {
                "llm": backends.llm if backends.llm == "stub" else f"{backends.llm} · {backends.llm_model}",
                "vision": backends.vision if backends.vision == "stub" else f"{backends.vision} · {backends.vision_model}",
                "image": f"{backends.image} · {backends.image_size}px",
                "memory": config.memory.backend,
                "image_embeddings": config.image_embeddings.backend,
            },
            "require_human_approval": config.safety.require_human_approval,
            "tick_interval_minutes": [
                config.scheduler.tick_min_minutes,
                config.scheduler.tick_max_minutes,
            ],
            "stop_file": stop_file_exists(self.project_root),
            "loop": self.loop.snapshot(),
            "job": self.jobs.snapshot()["current"],
        }

    def actions(self) -> list[dict[str, Any]]:
        return self._scheduler().action_availability()

    def artworks(self, status: str | None, limit: int) -> list[dict[str, Any]]:
        db = self._scheduler().db
        items = list(reversed(db.list_artworks(max(1, min(limit, 500)))))
        if status:
            items = [item for item in items if item["status"] == status]
        return [self._artwork_view(item, db) for item in items]

    def artwork(self, artwork_id: int) -> dict[str, Any]:
        db = self._scheduler().db
        artwork = db.get_artwork(artwork_id)
        if artwork is None:
            raise NotFound(f"artwork {artwork_id}")
        return self._artwork_view(artwork, db)

    def progress(self) -> dict[str, Any]:
        return progress_report(self._scheduler().db)

    def process(self, artwork_id: int) -> dict[str, Any]:
        """How a work came to be: every version from the first sketch to the latest."""
        db = self._scheduler().db
        artwork = db.get_artwork(artwork_id)
        if artwork is None:
            raise NotFound(f"artwork {artwork_id}")
        chain = list(reversed(db.artwork_lineage(artwork_id))) + [artwork]
        seen = {item["id"] for item in chain}
        tip = artwork
        while True:  # follow the newest revision forward
            children = [c for c in db.artwork_children(int(tip["id"])) if c["id"] not in seen]
            if not children:
                break
            tip = children[-1]
            seen.add(tip["id"])
            chain.append(tip)
        steps = []
        for item in chain:
            view = self._artwork_view(item, db)
            event = db.creation_event(int(item["id"]))
            data = ((event or {}).get("result") or {}).get("data") or {}
            layout = item["params"].get("layout")
            view["made_by"] = {
                "action": event["action"] if event else None,
                "when": event["ts"] if event else item["created_at"],
                "why": ((event or {}).get("result") or {}).get("reasoning") or "",
                "challenge": data.get("creative_challenge"),
                "layout": layout,
                "layout_description": LAYOUTS[layout]["description"] if layout in LAYOUTS else None,
                "canvas_colour": data.get("canvas_colour"),
                "novelty_before_saving": data.get("novelty_before_saving"),
                "addressed_feedback": data.get("addressed_feedback"),
                "changes_from_parent": data.get("changes_from_parent"),
            }
            series_id = item.get("series_id")
            series = db.get_series(int(series_id)) if series_id else None
            view["series"] = series["theme"] if series else None
            steps.append(view)
        return {"artwork_id": artwork_id, "steps": steps}

    def events(self, limit: int) -> list[dict[str, Any]]:
        db = self._scheduler().db
        return [self._event_view(e) for e in reversed(db.last_events(max(1, min(limit, 500))))]

    def diary(self, limit: int) -> dict[str, Any]:
        db = self._scheduler().db
        return {
            "statement": db.latest_statement(),
            "entries": list(reversed(db.last_diary_entries(max(1, min(limit, 500))))),
        }

    def requests(self) -> dict[str, Any]:
        db = self._scheduler().db
        requests = db.list_requests(limit=300)
        for request in requests:
            artwork = db.get_artwork(int(request["artwork_id"])) if request.get("artwork_id") else None
            request["artwork"] = artwork and {
                "id": artwork["id"],
                "title": (artwork["params"].get("plan") or {}).get("title") or "Untitled",
                "image_url": self.file_url(artwork["path"]),
            }
        return {"requests": requests, "statuses": list(REQUEST_STATUSES)}

    def answer_request(self, request_id: int, body: dict[str, Any]) -> dict[str, Any]:
        status = body.get("status")
        reply = body.get("reply", "")
        if not isinstance(status, str) or not isinstance(reply, str):
            raise ValueError("Send status and reply as text.")
        if len(reply) > 2000:
            raise ValueError("Keep the reply under 2000 characters.")
        db = self._scheduler().db
        db.answer_request(request_id, status, reply)
        return db.get_request(request_id) or {}

    def rate(self, artwork_id: int, body: dict[str, Any]) -> dict[str, Any]:
        ratings = {"up": 1, "down": -1, "clear": None}
        rating = body.get("rating")
        comment = body.get("comment", "")
        if rating not in ratings or not isinstance(comment, str):
            raise ValueError("Send rating as up, down or clear, and comment as text.")
        if len(comment) > 500:
            raise ValueError("Keep the comment under 500 characters.")
        db = self._scheduler().db
        if db.get_artwork(artwork_id) is None:
            raise ValueError(f"There is no artwork #{artwork_id}.")
        db.rate_artwork(artwork_id, ratings[rating], comment)
        return {"rating": rating}

    def memory(self, query: str, k: int) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Type something to search for.")
        scheduler = self._scheduler()
        config = scheduler.config
        memory = create_memory(
            config.memory.backend,
            scheduler.db,
            self.project_root / "data" / "chroma",
            config.memory.embedding_model,
        )
        return memory.search(query, k=max(1, min(k, 50)))

    def sources(self, limit: int) -> list[dict[str, Any]]:
        db = self._scheduler().db
        items = []
        for source in reversed(db.list_sources(max(1, min(limit, 500)))):
            study = db.get_study(int(source["id"]))
            items.append(
                {
                    **source,
                    "image_url": self.file_url(source.get("local_path")),
                    "notes": study["notes"] if study else None,
                }
            )
        return items

    def doctor(self) -> list[dict[str, Any]]:
        scheduler = self._scheduler()
        return [
            {"name": name, "passed": passed, "details": details}
            for name, passed, details in collect_doctor_checks(scheduler.config, scheduler.db)
        ]

    # -- write endpoints -------------------------------------------------
    def start_tick(self, body: dict[str, Any]) -> dict[str, Any]:
        action = body.get("action")
        params = body.get("params")
        dry_run = bool(body.get("dry_run", False))
        valid_actions = set(self._scheduler().actions)
        if action is not None and action not in valid_actions:
            raise ValueError(f"Unknown action {action!r}.")
        if params is not None and not isinstance(params, dict):
            raise ValueError("params must be an object.")
        if params and action is None:
            raise ValueError("params can only be given with a chosen action.")
        if self.loop.running():
            raise BusyError("Stop the autonomous loop before running actions by hand.")
        label = f"{'Dry run: ' if dry_run else ''}{action or 'artist chooses'}"
        return self.jobs.submit(label, self._tick_job(action, params or None, dry_run))

    def start_loop(self, body: dict[str, Any]) -> dict[str, Any]:
        config, _ = load_config(self.config_path)
        low = body.get("min_minutes", config.scheduler.tick_min_minutes)
        high = body.get("max_minutes", config.scheduler.tick_max_minutes)
        try:
            low, high = float(low), float(high)
        except (TypeError, ValueError) as error:
            raise ValueError("Interval minutes must be numbers.") from error
        if stop_file_exists(self.project_root):
            raise ValueError("Delete the STOP file in the project folder first.")
        self.loop.start(low, high)
        return self.loop.snapshot()

    def stop_loop(self) -> dict[str, Any]:
        self.loop.stop()
        return self.loop.snapshot()

    def review(self, artwork_id: int, approve: bool) -> dict[str, Any]:
        db = self._scheduler().db
        summary = review_pending(self.project_root, db, artwork_id, approve)
        return {"summary": summary}

    def build_gallery(self) -> dict[str, Any]:
        scheduler = self._scheduler()
        path = build_gallery(self.project_root, scheduler.db)
        return {"url": self.file_url(path.relative_to(self.project_root).as_posix())}

    def start_consolidation(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            scheduler = self._scheduler(real_llm=True)
            memories = consolidate(
                scheduler.db,
                Diary(scheduler.db),
                scheduler._get_memory(),
                scheduler._generate_action_llm,
            )
            return {"summary": f"Consolidated {len(memories)} memories.", "memories": memories}

        if self.loop.running():
            raise BusyError("Stop the autonomous loop first.")
        return self.jobs.submit("consolidate memories", run)


def _int(query: dict[str, list[str]], name: str, default: int) -> int:
    try:
        return int(query.get(name, [default])[0])
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error


class Handler(BaseHTTPRequestHandler):
    """Routes requests to the StudioApp attached to the server."""

    server: "StudioServer"
    server_version = "StudioUI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib name
        return  # keep the terminal for studio output

    # -- plumbing --------------------------------------------------------
    def _host_allowed(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _dispatch(self, fn) -> None:
        try:
            self._json(HTTPStatus.OK, fn())
        except NotFound as error:
            self._error(HTTPStatus.NOT_FOUND, f"Not found: {error}")
        except BusyError as error:
            self._error(HTTPStatus.CONFLICT, str(error))
        except (ValueError, ValidationError) as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # noqa: BLE001 - reported to the page
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    # -- GET -------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - stdlib name
        if not self._host_allowed():
            self._error(HTTPStatus.FORBIDDEN, "Unexpected Host header.")
            return
        app = self.server.app
        url = urlparse(self.path)
        path, query = url.path, parse_qs(url.query)
        if path in {"/", "/index.html"}:
            self._static("index.html")
        elif path.startswith("/static/"):
            self._static(path.removeprefix("/static/"))
        elif path.startswith("/files/"):
            self._file(path.removeprefix("/files/"))
        elif path == "/api/status":
            self._dispatch(app.status)
        elif path == "/api/actions":
            self._dispatch(app.actions)
        elif path == "/api/artworks":
            status = query.get("status", [""])[0] or None
            self._dispatch(lambda: app.artworks(status, _int(query, "limit", 200)))
        elif match := re.fullmatch(r"/api/artworks/(\d+)/process", path):
            self._dispatch(lambda: app.process(int(match.group(1))))
        elif match := re.fullmatch(r"/api/artworks/(\d+)", path):
            self._dispatch(lambda: app.artwork(int(match.group(1))))
        elif path == "/api/events":
            self._dispatch(lambda: app.events(_int(query, "limit", 100)))
        elif path == "/api/progress":
            self._dispatch(app.progress)
        elif path == "/api/diary":
            self._dispatch(lambda: app.diary(_int(query, "limit", 100)))
        elif path == "/api/memory":
            q = query.get("q", [""])[0]
            self._dispatch(lambda: app.memory(q, _int(query, "k", 8)))
        elif path == "/api/sources":
            self._dispatch(lambda: app.sources(_int(query, "limit", 100)))
        elif path == "/api/doctor":
            self._dispatch(app.doctor)
        elif path == "/api/requests":
            self._dispatch(app.requests)
        elif path == "/api/job":
            self._dispatch(app.jobs.snapshot)
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")

    def _static(self, name: str) -> None:
        target = (STATIC_DIR / name).resolve()
        try:
            target.relative_to(STATIC_DIR)
        except ValueError:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")
            return
        if not target.is_file():
            self._error(HTTPStatus.NOT_FOUND, "Not found.")
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith("javascript"):
            content_type += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def _file(self, relative: str) -> None:
        from urllib.parse import unquote

        try:
            target = self.server.app.resolve_file(unquote(relative))
        except NotFound:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type == "text/html":
            content_type += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    # -- POST ------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802 - stdlib name
        if not self._host_allowed():
            self._error(HTTPStatus.FORBIDDEN, "Unexpected Host header.")
            return
        if self.headers.get("X-Studio-UI") != "1":
            self._error(HTTPStatus.FORBIDDEN, "Missing X-Studio-UI header.")
            return
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body too large.")
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._error(HTTPStatus.BAD_REQUEST, "Body must be JSON.")
            return
        if not isinstance(body, dict):
            self._error(HTTPStatus.BAD_REQUEST, "Body must be a JSON object.")
            return

        app = self.server.app
        path = urlparse(self.path).path
        if path == "/api/tick":
            self._dispatch(lambda: app.start_tick(body))
        elif path == "/api/loop/start":
            self._dispatch(lambda: app.start_loop(body))
        elif path == "/api/loop/stop":
            self._dispatch(app.stop_loop)
        elif match := re.fullmatch(r"/api/artworks/(\d+)/(approve|reject)", path):
            artwork_id, verb = int(match.group(1)), match.group(2)
            self._dispatch(lambda: app.review(artwork_id, verb == "approve"))
        elif match := re.fullmatch(r"/api/artworks/(\d+)/rate", path):
            artwork_id = int(match.group(1))
            self._dispatch(lambda: app.rate(artwork_id, body))
        elif match := re.fullmatch(r"/api/requests/(\d+)", path):
            request_id = int(match.group(1))
            self._dispatch(lambda: app.answer_request(request_id, body))
        elif path == "/api/gallery/build":
            self._dispatch(app.build_gallery)
        elif path == "/api/consolidate":
            self._dispatch(app.start_consolidation)
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")


class StudioServer(ThreadingHTTPServer):
    """HTTP server carrying the StudioApp instance."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], app: StudioApp):
        super().__init__(address, Handler)
        self.app = app


def make_server(config_path: Path, host: str = "127.0.0.1", port: int = 8765) -> StudioServer:
    """Create (but do not start) the control-panel server."""
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The control panel only listens on this computer (127.0.0.1).")
    return StudioServer((host, port), StudioApp(config_path))

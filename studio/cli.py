"""Command-line interface for Phase 0."""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .actions import get_actions
from .backends.llm import StubLLM, create_llm_backend
from .config import load_config
from .db import Database, utc_now
from .gallery import build_gallery
from .health import health_report
from .improvement_requests import request_system_fix
from .memory.consolidate import consolidate
from .memory.diary import Diary
from .memory.semantic import create_memory
from .scheduler import Scheduler


def _console_path(path: Path) -> str:
    """Render a path safely even when the Windows console uses a legacy code page."""
    return str(path).encode("ascii", "backslashreplace").decode("ascii")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m studio")
    parser.add_argument("--config", type=Path, help="Path to config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init", help="Create runtime folders and initialize SQLite")
    subparsers.add_parser("doctor", help="Check configured backends and local dependencies")

    tick_parser = subparsers.add_parser("tick", help="Run one studio tick")
    tick_parser.add_argument("--once", action="store_true", help="Explicitly run one tick")
    tick_parser.add_argument("--force-action", choices=list(get_actions()))
    tick_parser.add_argument(
        "--params",
        help="JSON object of parameters for --force-action",
    )
    tick_parser.add_argument("--dry-run", action="store_true")

    run_parser = subparsers.add_parser("run", help="Run the continuous tick loop")
    run_parser.add_argument("--max-ticks", type=int, help=argparse.SUPPRESS)
    subparsers.add_parser("status", help="Show state, caps, and artwork counts")
    events_parser = subparsers.add_parser("events", help="Show recent events")
    events_parser.add_argument("--last", type=int, default=20)
    health_parser = subparsers.add_parser(
        "health", help="Which actions keep failing or being skipped lately (JSON)"
    )
    health_parser.add_argument("--last", type=int, default=100, help="events to check")
    system_parser = subparsers.add_parser(
        "system-request", help="File a system fix for the caretaker (shown in the panel)"
    )
    system_parser.add_argument("ask", help="what the caretaker needs to do")
    system_parser.add_argument("--why", default="", help="what goes wrong without it")
    sources_parser = subparsers.add_parser("sources", help="Show saved source provenance")
    sources_parser.add_argument("--last", type=int, default=20)
    requests_parser = subparsers.add_parser(
        "requests", help="Show the artist's improvement requests (answer them in the panel)"
    )
    requests_parser.add_argument("--status", choices=["open", "approved", "declined", "done"])
    library_parser = subparsers.add_parser(
        "library", help="Show the artist's books, or add public-domain art books"
    )
    library_parser.add_argument(
        "library_action",
        nargs="?",
        default="list",
        choices=["list", "add-recommended", "add-inspiration", "add-gutenberg", "add-file"],
        help=(
            "list (default); add-recommended (art books); add-inspiration (poetry and "
            "nature writing); add-gutenberg NUMBER... [--inspiration]; add-file PATH --title T"
        ),
    )
    library_parser.add_argument("items", nargs="*", help="Gutenberg numbers, or one text file")
    library_parser.add_argument("--title", help="title for add-file")
    library_parser.add_argument("--author", default="", help="author for add-file")
    library_parser.add_argument(
        "--inspiration", action="store_true",
        help="the book is for inspiration (not about art) for add-gutenberg or add-file",
    )
    memory_parser = subparsers.add_parser("memory", help="Search semantic memories")
    memory_parser.add_argument("--query", required=True)
    memory_parser.add_argument("--k", type=int, default=5)
    diary_parser = subparsers.add_parser("diary", help="Show recent diary entries")
    diary_parser.add_argument("--last", type=int, default=5)
    subparsers.add_parser("consolidate", help="Consolidate recent events into memories")
    artworks_parser = subparsers.add_parser("artworks", help="List recent artworks")
    artworks_parser.add_argument("--last", type=int, default=20)
    approve_parser = subparsers.add_parser("approve", help="Publish a pending artwork")
    approve_parser.add_argument("artwork_id", type=int)
    reject_parser = subparsers.add_parser("reject", help="Archive a pending artwork")
    reject_parser.add_argument("artwork_id", type=int)
    subparsers.add_parser("build-gallery", help="Write data/gallery/index.html")
    ui_parser = subparsers.add_parser("ui", help="Open the local control panel in a browser")
    ui_parser.add_argument("--port", type=int, default=8765)
    ui_parser.add_argument(
        "--no-browser", action="store_true", help="Start the server without opening a browser"
    )
    reset_parser = subparsers.add_parser("reset", help="Delete everything under data/")
    reset_parser.add_argument(
        "--yes", action="store_true", help="Confirm deleting the studio's data"
    )
    return parser


def collect_doctor_checks(config, db: Database) -> list[tuple[str, bool, str]]:
    """Check every backend and return (name, passed, details or fix hint)."""
    checks: list[tuple[str, bool, str]] = []
    try:
        db.initialize()
        db.initialize_state(config.state.starting_energy)
        checks.append(("SQLite database", True, _console_path(db.path)))
    except Exception as error:
        checks.append(("SQLite database", False, f"Run `python -m studio init`: {error}"))

    llm_backend = config.backends.llm
    if llm_backend == "stub":
        checks.append(("llm backend", True, "stub backend ready"))
    elif llm_backend == "ollama":
        try:
            request = urllib.request.Request(
                f"{config.backends.ollama_url.rstrip('/')}/api/tags",
                method="GET",
            )
            with urllib.request.urlopen(
                request,
                timeout=min(config.backends.request_timeout_seconds, 5),
            ) as response:
                body = response.read().decode("utf-8")
            model_name = config.backends.llm_model
            if model_name not in body:
                checks.append(
                    (
                        "llm backend",
                        False,
                        f"Ollama is reachable but model {model_name!r} is not listed; "
                        f"run `ollama pull {model_name}`",
                    )
                )
            else:
                checks.append(("llm backend", True, f"Ollama model {model_name!r} is ready"))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            checks.append(
                (
                    "llm backend",
                    False,
                    f"Cannot reach Ollama at {config.backends.ollama_url}: {error}; "
                    "start Ollama and retry",
                )
            )
    else:
        missing = [
            variable
            for variable in (
                config.backends.openai_base_url_env,
                config.backends.openai_api_key_env,
            )
            if not os.environ.get(variable)
        ]
        checks.append(
            (
                "llm backend",
                not missing,
                "OpenAI-compatible environment configured"
                if not missing
                else f"Set environment variable(s): {', '.join(missing)}",
            )
        )

    vision_backend = config.backends.vision
    if vision_backend == "stub":
        checks.append(("vision backend", True, "stub vision ready"))
    elif vision_backend == "ollama":
        try:
            request = urllib.request.Request(
                f"{config.backends.vision_ollama_url.rstrip('/')}/api/tags",
                method="GET",
            )
            with urllib.request.urlopen(
                request,
                timeout=min(config.backends.request_timeout_seconds, 5),
            ) as response:
                body = response.read().decode("utf-8")
            model_name = config.backends.vision_model
            ready = model_name in body
            checks.append(
                (
                    "vision backend",
                    ready,
                    f"Ollama vision model {model_name!r} is ready"
                    if ready
                    else f"Run `ollama pull {model_name}`",
                )
            )
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            checks.append(
                (
                    "vision backend",
                    False,
                    f"Cannot reach Ollama at {config.backends.vision_ollama_url}: {error}",
                )
            )
    else:
        missing = [
            variable
            for variable in (
                config.backends.vision_base_url_env,
                config.backends.vision_api_key_env,
            )
            if not os.environ.get(variable)
        ]
        checks.append(
            (
                "vision backend",
                not missing,
                "OpenAI-compatible vision environment configured"
                if not missing
                else f"Set environment variable(s): {', '.join(missing)}",
            )
        )

    image_backend = config.backends.image
    image_ready = importlib.util.find_spec("PIL") is not None
    if image_backend == "pillow":
        image_message = (
            f"Pillow canvas renderer ready at {config.backends.image_size}px"
            if image_ready
            else "Install the required Pillow dependency with `python -m pip install -e .`"
        )
    elif image_backend == "stub":
        image_message = (
            "stub image backend ready"
            if image_ready
            else "Install the required Pillow dependency with `python -m pip install -e .`"
        )
    elif image_backend == "diffusers":
        missing = [
            name for name in ("torch", "diffusers") if importlib.util.find_spec(name) is None
        ]
        image_ready = image_ready and not missing
        image_message = (
            f"diffusion painter ready ({config.backends.diffusion.model})"
            if image_ready
            else f"This Python ({sys.executable}) lacks {', '.join(missing)}; run the studio "
            "with the project's .venv Python, or `pip install -e .[diffusion]`"
        )
    else:
        image_message = (
            f"{image_backend!r} image backend is not implemented yet; "
            "choose 'pillow', 'diffusers' or 'stub'"
        )
    checks.append(
        (
            "image backend",
            image_ready and image_backend in {"pillow", "stub", "diffusers"},
            image_message,
        )
    )

    if config.image_embeddings.backend == "stub":
        checks.append(("image embeddings", True, "offline RGB feature vectors ready"))
    else:
        ready = importlib.util.find_spec("open_clip") is not None
        checks.append(
            (
                "image embeddings",
                ready,
                f"OpenCLIP {config.image_embeddings.model} configured for CPU"
                if ready
                else 'Install with `python -m pip install -e ".[phase2]"`',
            )
        )

    if config.memory.backend == "stub":
        checks.append(("semantic memory", True, "offline SQLite lexical search ready"))
    else:
        dependencies_ready = all(
            importlib.util.find_spec(module) is not None
            for module in ("chromadb", "sentence_transformers")
        )
        checks.append(
            (
                "semantic memory",
                dependencies_ready,
                "Chroma and Sentence Transformers installed; embedding model loads on first use"
                if dependencies_ready
                else 'Install Phase 1 dependencies with `python -m pip install -e ".[phase1]"`',
            )
        )

    checks.append(
        (
            "artwork sources",
            True,
            "Met and Art Institute of Chicago clients use public-domain filters; "
            "Wikipedia client is configured with a descriptive User-Agent; "
            "doctor does not issue source API requests",
        )
    )

    return checks


def _print_doctor(config, db: Database) -> bool:
    checks = collect_doctor_checks(config, db)
    for name, passed, details in checks:
        print(f"{'PASS' if passed else 'FAIL'} {name}: {details}")
    return all(passed for _, passed, _ in checks)


def _show_status(config, db: Database) -> None:
    state = db.get_state()
    print(f"Energy: {state.get('energy', '100')}")
    print(f"Active project: {state.get('active_project_id') or '(none)'}")
    print(f"Mood: {state.get('mood', 'curious')}")
    print("Caps used today:")
    from .safety import remaining_cap

    for action, limit in sorted(config.safety.daily_caps.items()):
        remaining = remaining_cap(db, config, action)
        print(f"  {action}: {limit - (remaining or 0)}/{limit}")
    queued = state.get("queued_action")
    print(f"Queued action: {queued or '(none)'}")
    counts = db.artwork_counts()
    print("Artworks by status:")
    if counts:
        for status, count in sorted(counts.items()):
            print(f"  {status}: {count}")
    else:
        print("  (none)")


def _show_events(db: Database, limit: int) -> None:
    if limit < 1:
        raise ValueError("--last must be at least 1")
    events = db.last_events(limit)
    if not events:
        print("No events recorded.")
        return
    print(f"{'ID':>4} {'TICK':>5} {'ACTION':<18} {'STATUS':<9} SUMMARY")
    for event in events:
        summary = event["result"].get("summary", "")
        print(
            f"{event['id']:>4} {event['tick_id']:>5} {event['action']:<18} "
            f"{event['status']:<9} {summary}"
        )


def _show_artworks(db: Database, limit: int) -> None:
    if limit < 1:
        raise ValueError("--last must be at least 1")
    artworks = db.list_artworks(limit)
    if not artworks:
        print("No artworks yet.")
        return
    print(f"{'ID':>4} {'PARENT':>6} {'STAGE':<10} {'STATUS':<10} {'DECISION':<9} {'SCORE':>5} TITLE")
    for artwork in artworks:
        critique = artwork["critique"] or {}
        decision = (artwork["decision"] or {}).get("choice", "")
        title = (artwork["publication"] or {}).get("title") or (
            artwork["params"].get("plan") or {}
        ).get("title", "")
        score = critique.get("overall")
        print(
            f"{artwork['id']:>4} {artwork['parent_id'] or '':>6} {artwork['stage']:<10} "
            f"{artwork['status']:<10} {decision:<9} "
            f"{'' if score is None else score:>5} {title}"
        )


def review_pending(project_root: Path, db: Database, artwork_id: int, approve: bool) -> str:
    """Approve or reject a pending artwork, record an event, and return a summary."""
    artwork = db.get_artwork(artwork_id)
    if artwork is None:
        raise ValueError(f"Artwork {artwork_id} does not exist.")
    if artwork["status"] != "pending":
        raise ValueError(
            f"Artwork {artwork_id} is {artwork['status']}, not pending approval."
        )
    publication = dict(artwork["publication"] or {})
    action = "approve" if approve else "reject"
    if approve:
        publication["published_at"] = utc_now()
        db.set_publication(artwork_id, publication, "published")
        summary = f"Approved and published artwork {artwork_id}."
    else:
        publication["rejected_at"] = utc_now()
        db.set_publication(artwork_id, publication, "archived")
        summary = f"Rejected artwork {artwork_id}; it is archived."
    tick_id = db.create_tick("cli")
    db.add_event(
        tick_id, action, {"artwork_id": artwork_id}, {"summary": summary}, "ok", None, 0.0
    )
    db.finish_tick(tick_id, action, "ok")
    if approve:
        build_gallery(project_root, db)
    return summary


def _reset_data(project_root: Path, confirmed: bool) -> None:
    """Delete the project's data folder, refusing anything outside the project."""
    root = project_root.resolve()
    data_dir = (root / "data").resolve()
    if data_dir.parent != root or data_dir.name != "data":
        raise ValueError(f"Refusing to delete unexpected data path: {data_dir}")
    if not confirmed:
        print(
            f"This deletes everything in {_console_path(data_dir)} (database, images, "
            "memories, logs, gallery). Re-run with `reset --yes` to confirm."
        )
        return
    if data_dir.exists():
        shutil.rmtree(data_dir)
    print(f"Deleted {_console_path(data_dir)}")


def _run_ui(config_path: Path, port: int, open_browser: bool) -> int:
    """Serve the control panel until Ctrl+C."""
    import threading
    import webbrowser

    from .webui.server import make_server

    try:
        server = make_server(config_path, port=port)
    except OSError as error:
        raise OSError(
            f"Port {port} is busy (is the panel already open?). "
            f"Try `python -m studio ui --port {port + 1}`. ({error})"
        ) from error
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Studio control panel: {url}")
    print("Keep this window open while you use it. Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping the control panel.")
    finally:
        server.app.loop.stop("control panel closed")
        server.server_close()
    return 0


def _library_command(args: argparse.Namespace, db: Database, project_root: Path) -> None:
    from .library import INSPIRATION_BOOKS, RECOMMENDED_BOOKS, add_book_text, download_gutenberg

    action = args.library_action
    kind = "inspiration" if getattr(args, "inspiration", False) else "art"
    if action in ("add-recommended", "add-inspiration"):
        shelf = RECOMMENDED_BOOKS if action == "add-recommended" else INSPIRATION_BOOKS
        kind = "art" if action == "add-recommended" else "inspiration"
        for number, title, author in shelf:
            try:
                book, added = download_gutenberg(
                    db, project_root, number, title, author, kind=kind
                )
            except Exception as error:  # keep going: one failed book should not stop the rest
                print(f"Could not add {title}: {error}")
                continue
            print(f"{'Added' if added else 'Already have'}: {book['title']} ({book['sections']} parts)")
    elif action == "add-gutenberg":
        if not args.items:
            raise ValueError("Give one or more Project Gutenberg book numbers.")
        for item in args.items:
            book, added = download_gutenberg(db, project_root, int(item), kind=kind)
            print(f"{'Added' if added else 'Already have'}: {book['title']} ({book['sections']} parts)")
    elif action == "add-file":
        if len(args.items) != 1 or not args.title:
            raise ValueError("Use: library add-file PATH --title TITLE [--author AUTHOR]")
        path = Path(args.items[0])
        book, added = add_book_text(
            db, project_root, path.read_text(encoding="utf-8", errors="replace"),
            args.title, args.author, path.resolve().as_uri(), "User-provided text; rights not verified",
            kind,
        )
        print(f"{'Added' if added else 'Already have'}: {book['title']} ({book['sections']} parts)")
    books = db.list_books()
    if action == "list" and not books:
        print("The library is empty. Add books with: python -m studio library add-recommended")
    if action == "list":
        for book in books:
            progress = "finished" if book["finished_at"] else (
                f"part {book['next_section'] + 1} of {book['sections']}"
            )
            print(
                f"{book['id']:>3} {book['title']} - {book['author'] or 'unknown'} "
                f"({book.get('kind') or 'art'}) [{progress}]"
            )


def main(argv: list[str] | None = None) -> int:
    """Run a CLI command and return its process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config, config_path = load_config(args.config)
        project_root = config_path.parent
        data_dir = project_root / "data"
        db = Database(data_dir / "studio.db")
        llm = (
            create_llm_backend(config.backends)
            if args.command in {"tick", "run", "consolidate"}
            else StubLLM()
        )
        scheduler = Scheduler(
            config,
            project_root,
            db=db,
            llm=llm,
        )

        if args.command == "reset":
            # Handled before any other command touches the data folder.
            _reset_data(project_root, args.yes)
            if args.yes:
                scheduler.initialize()
                print("Re-initialized an empty studio.")
            return 0
        if args.command == "ui":
            scheduler.initialize()
            return _run_ui(config_path, args.port, not args.no_browser)
        if args.command == "init":
            scheduler.initialize()
            print(f"Initialized studio at {_console_path(project_root)}")
            print(f"Database: {_console_path(db.path)}")
        elif args.command == "doctor":
            data_dir.mkdir(parents=True, exist_ok=True)
            return 0 if _print_doctor(config, db) else 1
        elif args.command == "tick":
            scheduler.initialize()
            tick_id = scheduler.run_tick(
                force_action=args.force_action,
                dry_run=args.dry_run,
                action_params=_parse_action_params(args.params),
            )
            if tick_id is None:
                print("STOP file detected; no tick was run.")
            if args.once or tick_id is not None:
                return 0
        elif args.command == "run":
            scheduler.initialize()
            scheduler.run(max_ticks=args.max_ticks)
        elif args.command == "status":
            scheduler.initialize()
            _show_status(config, db)
        elif args.command == "events":
            scheduler.initialize()
            _show_events(db, args.last)
        elif args.command == "health":
            scheduler.initialize()
            if args.last < 1:
                raise ValueError("--last must be at least 1")
            print(json.dumps(health_report(db, args.last), indent=2, ensure_ascii=False))
        elif args.command == "system-request":
            scheduler.initialize()
            filed = request_system_fix(db, args.ask, args.why)
            print(f"Request {filed['request_id']}: {filed['result']}")
        elif args.command == "sources":
            scheduler.initialize()
            if args.last < 1:
                raise ValueError("--last must be at least 1")
            for source in db.list_sources(args.last):
                print(
                    f"{source['id']:>4} {source['provider']:<10} {source['title']} | "
                    f"{source['license']} | {source['url']}"
                )
        elif args.command == "requests":
            scheduler.initialize()
            found = db.list_requests(args.status)
            if not found:
                print("No requests.")
            for request in found:
                felt = f" (felt {request['times_felt']}x)" if request["times_felt"] > 1 else ""
                print(f"{request['id']:>4} [{request['status']}] {request['ask']}{felt}")
                if request["why"]:
                    print(f"       why: {request['why']}")
                if request["reply"]:
                    print(f"       your reply: {request['reply']}")
        elif args.command == "library":
            scheduler.initialize()
            _library_command(args, db, project_root)
        elif args.command == "memory":
            scheduler.initialize()
            if args.k < 1:
                raise ValueError("--k must be at least 1")
            memory = create_memory(
                config.memory.backend,
                db,
                data_dir / "chroma",
                config.memory.embedding_model,
            )
            for item in memory.search(args.query, args.k):
                print(f"{item['score']:.3f} {item['text']}")
        elif args.command == "diary":
            scheduler.initialize()
            for entry in Diary(db).recent(args.last):
                print(f"[{entry['ts']}] {entry['kind']}: {entry['text']}")
        elif args.command == "consolidate":
            scheduler.initialize()
            memory = create_memory(
                config.memory.backend,
                db,
                data_dir / "chroma",
                config.memory.embedding_model,
            )
            memories = consolidate(
                db,
                Diary(db),
                memory,
                scheduler._generate_action_llm,
            )
            print(f"Consolidated {len(memories)} memories:")
            for item in memories:
                print(f"- {item}")
        elif args.command == "artworks":
            scheduler.initialize()
            _show_artworks(db, args.last)
        elif args.command in {"approve", "reject"}:
            scheduler.initialize()
            approve = args.command == "approve"
            print(review_pending(project_root, db, args.artwork_id, approve))
            if approve:
                gallery = project_root / "data" / "gallery" / "index.html"
                print(f"Gallery: {_console_path(gallery)}")
        elif args.command == "build-gallery":
            scheduler.initialize()
            print(f"Gallery: {_console_path(build_gallery(project_root, db))}")
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def _parse_action_params(raw_params: str | None) -> dict[str, object] | None:
    """Parse optional forced-action params as a JSON object."""
    if raw_params is None:
        return None
    try:
        params = json.loads(raw_params)
    except json.JSONDecodeError as error:
        raise ValueError(f"--params must be valid JSON: {error}") from error
    if not isinstance(params, dict):
        raise ValueError("--params must be a JSON object")
    return params


if __name__ == "__main__":
    raise SystemExit(main())

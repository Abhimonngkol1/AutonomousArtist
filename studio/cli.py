"""Command-line interface for Phase 0."""

import argparse
import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .backends.llm import StubLLM, create_llm_backend
from .config import load_config
from .db import Database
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
    tick_parser.add_argument("--force-action", choices=[
        "seek_inspiration", "study_artwork", "research", "reflect", "experiment",
        "develop", "critique", "decide", "publish", "rest",
    ])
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
    sources_parser = subparsers.add_parser("sources", help="Show saved source provenance")
    sources_parser.add_argument("--last", type=int, default=20)
    memory_parser = subparsers.add_parser("memory", help="Search semantic memories")
    memory_parser.add_argument("--query", required=True)
    memory_parser.add_argument("--k", type=int, default=5)
    diary_parser = subparsers.add_parser("diary", help="Show recent diary entries")
    diary_parser.add_argument("--last", type=int, default=5)
    subparsers.add_parser("consolidate", help="Consolidate recent events into memories")
    return parser


def _print_doctor(config, db: Database) -> bool:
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
    else:
        image_message = (
            f"{image_backend!r} image backend is not implemented yet; "
            "choose 'pillow' or 'stub'"
        )
    checks.append(
        (
            "image backend",
            image_ready and image_backend in {"pillow", "stub"},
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
        elif args.command == "sources":
            scheduler.initialize()
            if args.last < 1:
                raise ValueError("--last must be at least 1")
            for source in db.list_sources(args.last):
                print(
                    f"{source['id']:>4} {source['provider']:<10} {source['title']} | "
                    f"{source['license']} | {source['url']}"
                )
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

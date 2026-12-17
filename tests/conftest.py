"""Shared test helpers."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Model-backed settings that tests must never inherit from the user's live config.
OFFLINE_BACKENDS = {"llm": "stub", "vision": "stub", "image": "pillow"}


def write_offline_config(destination: Path) -> Path:
    """Copy the project's config.yaml with every model backend forced offline.

    Tests then exercise the real caps, limits, and settings while staying fast
    and deterministic whatever backends the checked-in config selects.
    """
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
    raw.setdefault("backends", {}).update(OFFLINE_BACKENDS)
    raw.setdefault("memory", {})["backend"] = "stub"
    raw.setdefault("image_embeddings", {})["backend"] = "stub"
    # Research uses the faked Wikipedia client, never the open web.
    raw.setdefault("sources", {})["research_backend"] = "wikipedia"
    # Tests that need human approval switch it on explicitly.
    raw.setdefault("safety", {})["require_human_approval"] = False
    destination.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return destination

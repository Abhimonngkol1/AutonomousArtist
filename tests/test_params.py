"""Declared action params: prompt descriptions, validation, and fallbacks.

The cases mirror what qwen3:1.7b actually sent during the first live run.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from conftest import write_offline_config
from pydantic import ValidationError

from studio.actions.params import (
    DevelopParams,
    NoParams,
    ResearchParams,
    SeekParams,
    parse_params,
)
from studio.config import load_config
from studio.db import Database
from studio.scheduler import Scheduler
from studio.sources.http import PublicAPIClient, SourceRequestError
from studio.sources.met import MetClient


@pytest.fixture
def studio_root(tmp_path: Path) -> Path:
    write_offline_config(tmp_path / "config.yaml")
    return tmp_path


class FixedDecisionLLM:
    """Returns one fixed decision; other tasks fall back to the stub."""

    def __init__(self, action: str, params: dict[str, Any]):
        from studio.backends.llm import StubLLM

        self.decision = {
            "action": action,
            "reasoning": "Testing params.",
            "params": params,
            "expected_next": None,
        }
        self.stub = StubLLM(seed=1)
        self.contexts: list[dict[str, Any]] = []

    def generate(self, context: dict[str, Any]) -> str:
        if context.get("task"):
            return self.stub.generate(context)
        self.contexts.append(context)
        return json.dumps(self.decision)


def make_scheduler(studio_root: Path, llm) -> Scheduler:
    config, _ = load_config(studio_root / "config.yaml")
    scheduler = Scheduler(
        config, studio_root, db=Database(studio_root / "data" / "studio.db"), llm=llm
    )
    scheduler.initialize()
    return scheduler


def test_synonyms_and_numeric_text_are_normalized() -> None:
    assert parse_params(ResearchParams, {"topic": "Chiaroscuro"}) == {"query": "Chiaroscuro"}
    assert parse_params(ResearchParams, {"technique": " Impasto "}) == {"query": "Impasto"}
    assert parse_params(DevelopParams, {"artwork_id": "1"}) == {"artwork_id": 1}
    assert parse_params(SeekParams, {"Provider": "ARTIC", "theme": "rivers"}) == {
        "provider": "artic",
        "query": "rivers",
    }


def test_unknown_keys_are_dropped_and_bad_values_raise() -> None:
    assert parse_params(ResearchParams, {"action": "research", "query": "Fauvism"}) == {
        "query": "Fauvism"
    }
    assert parse_params(NoParams, {"topic": "anything"}) == {}
    with pytest.raises(ValidationError):
        parse_params(SeekParams, {"provider": "wikipedia"})
    with pytest.raises(ValidationError):
        parse_params(DevelopParams, {"artwork_id": 0})


def test_decision_prompt_lists_param_names(studio_root: Path) -> None:
    llm = FixedDecisionLLM("rest", {})
    scheduler = make_scheduler(studio_root, llm)
    scheduler.run_tick()
    listed = {a["name"]: a["params"] for a in llm.contexts[0]["allowed_actions"]}
    assert "query" in listed["research"]
    assert "prompt" in listed["experiment"]
    assert listed["rest"] == {}


def test_model_params_with_text_ids_reach_the_action(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, FixedDecisionLLM("rest", {}))
    scheduler.run_tick(force_action="experiment")
    artwork_id = scheduler.db.last_events(1)[0]["result"]["data"]["artwork_id"]
    scheduler.llm = scheduler.decision.backend = FixedDecisionLLM(
        "develop", {"artwork_id": str(artwork_id), "type": "refine"}
    )

    scheduler.run_tick()

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "ok", event["error"]
    assert event["params"] == {"artwork_id": artwork_id}
    assert event["result"]["data"]["parent_id"] == artwork_id


def test_unusable_model_params_fall_back_to_defaults(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, FixedDecisionLLM("experiment", {"prompt": ""}))

    scheduler.run_tick()

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "ok", event["error"]
    assert event["params"] == {}
    assert "prompt" in event["result"]["params_error"]


def test_forced_params_are_checked_strictly(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root, FixedDecisionLLM("rest", {}))

    scheduler.run_tick(force_action="seek_inspiration", action_params={"provider": "wikipedia"})

    event = scheduler.db.last_events(1)[0]
    assert event["status"] == "error"
    assert "provider" in event["error"]


def test_met_search_skips_objects_that_no_longer_exist() -> None:
    http = Mock(spec=PublicAPIClient)
    http.get_json.side_effect = [
        {"objectIDs": [404, 11]},
        SourceRequestError("Source returned HTTP 404.", status_code=404),
        {
            "objectID": 11,
            "isPublicDomain": True,
            "title": "Open painting",
            "primaryImageSmall": "https://images.metmuseum.org/work.jpg",
        },
    ]

    works = MetClient(http).search("landscape", limit=1)

    assert [work.source_id for work in works] == ["11"]


def test_met_search_still_raises_other_errors() -> None:
    http = Mock(spec=PublicAPIClient)
    http.get_json.side_effect = [
        {"objectIDs": [12]},
        SourceRequestError("Source returned HTTP 503.", status_code=503),
    ]
    with pytest.raises(SourceRequestError):
        MetClient(http).search("landscape", limit=1)

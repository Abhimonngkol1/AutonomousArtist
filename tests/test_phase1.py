"""Acceptance tests for Phase 0 regressions and Phase 1 memory features."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import yaml
from unittest.mock import patch

import pytest
from conftest import write_offline_config

from studio.backends.llm import (
    LLMBackend,
    OllamaLLM,
    OpenAICompatibleLLM,
    create_llm_backend,
)
from studio.config import load_config
from studio.db import Database
from studio.memory.diary import Diary
from studio.memory.semantic import StubSemanticMemory
from studio.scheduler import Scheduler

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def studio_root(tmp_path: Path) -> Path:
    write_offline_config(tmp_path / "config.yaml")
    return tmp_path


def make_scheduler(root: Path, llm: LLMBackend | None = None) -> Scheduler:
    config, config_path = load_config(root / "config.yaml")
    db = Database(root / "data" / "studio.db")
    scheduler = Scheduler(config, config_path.parent, db=db, llm=llm)
    scheduler.initialize()
    return scheduler


def test_fifty_stub_ticks_only_choose_allowed_actions(studio_root: Path) -> None:
    config_path = studio_root / "config.yaml"
    text = config_path.read_text(encoding="utf-8").replace(
        "consolidation_interval: 20", "consolidation_interval: 100"
    )
    config_path.write_text(text, encoding="utf-8")
    class RestOnlyLLM:
        def generate(self, context: dict) -> str:
            return json.dumps(
                {
                    "action": "rest",
                    "reasoning": "This keeps the regression test offline.",
                    "params": {},
                    "expected_next": None,
                }
            )

    scheduler = make_scheduler(studio_root, RestOnlyLLM())

    for _ in range(50):
        assert scheduler.run_tick() is not None

    for event in scheduler.db.last_events(50):
        allowed = event["result"].get("allowed_actions")
        if allowed:
            assert event["action"] in allowed


def test_action_cap_blocks_experiment(studio_root: Path) -> None:
    config_path = studio_root / "config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["safety"]["daily_caps"] = {"experiment": 1}  # caps are optional; set one here
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    scheduler = make_scheduler(studio_root)

    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="rest")
    assert "experiment" not in scheduler.db.last_events(1)[0]["result"]["allowed_actions"]
    assert scheduler.db.cap_count(date.today().isoformat(), "experiment") == 1


def test_stop_file_prevents_tick(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    (studio_root / "STOP").touch()
    assert scheduler.run() == 0
    assert scheduler.run_tick() is None
    assert scheduler.db.recent_ticks() == []


class InvalidLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, _context: dict) -> str:
        self.calls += 1
        return "{bad json"


def test_invalid_decision_falls_back_to_rest(studio_root: Path) -> None:
    backend = InvalidLLM()
    scheduler = make_scheduler(studio_root, backend)

    scheduler.run_tick()
    event = scheduler.db.last_events(1)[0]
    assert backend.calls == 3
    assert event["action"] == "rest"
    assert event["error"]


def test_stub_memory_retrieves_relevant_items(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    memory = StubSemanticMemory(scheduler.db)
    memory.add("I keep returning to muted blue palettes and soft edges.")
    memory.add("I learn from precise geometric studies.")

    results = memory.search("muted blue palette", k=1)
    assert len(results) == 1
    assert "muted blue" in results[0]["text"]


def test_reflection_writes_diary_statement_and_memories(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)

    scheduler.run_tick(force_action="reflect")

    entries = Diary(scheduler.db).recent(5)
    assert [entry["kind"] for entry in entries] == ["reflection", "statement"]
    assert scheduler.db.latest_statement()
    sources = [m["metadata"]["source"] for m in scheduler.db.all_memories()]
    assert sources == ["reflection", "lesson", "statement"]


def test_consolidation_creates_three_to_seven_memories(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    scheduler.run_tick(force_action="rest")

    memories = scheduler.run_tick(force_action="rest")
    assert memories is not None
    from studio.memory.consolidate import consolidate

    statements = consolidate(
        scheduler.db,
        Diary(scheduler.db),
        StubSemanticMemory(scheduler.db),
        scheduler._generate_action_llm,
    )
    assert 3 <= len(statements) <= 7
    assert len(scheduler.db.all_memories()) == len(statements)
    assert Diary(scheduler.db).recent(1)[0]["kind"] == "consolidation"


def test_scheduled_consolidation_runs_at_configured_interval(studio_root: Path) -> None:
    config_path = studio_root / "config.yaml"
    text = config_path.read_text(encoding="utf-8").replace(
        "consolidation_interval: 20", "consolidation_interval: 2"
    )
    config_path.write_text(text, encoding="utf-8")
    scheduler = make_scheduler(studio_root)

    scheduler.run_tick(force_action="rest")
    scheduler.run_tick(force_action="rest")

    assert len(scheduler.db.all_memories()) == 3
    assert any(event["action"] == "consolidation" for event in scheduler.db.last_events(5))


def test_decision_event_logs_retrieved_memories(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    Diary(scheduler.db).add("statement", "I explore muted blue palettes.")
    StubSemanticMemory(scheduler.db).add("Muted blue palettes create quiet balance.")

    scheduler.run_tick(force_action="rest")

    result = scheduler.db.last_events(1)[0]["result"]
    assert result["retrieved_memories"]
    assert "muted blue" in result["retrieved_memories"][0]["text"].lower()


def test_chat_adapters_form_expected_endpoints_and_payloads() -> None:
    ollama = OllamaLLM("http://localhost:11434/", "local-model", 5)
    openai = OpenAICompatibleLLM("https://example.test/v1/", "secret-value", "model", 5)
    assert ollama.base_url == "http://localhost:11434"
    assert openai.base_url == "https://example.test/v1"
    assert openai._messages({"user_prompt": "test"})[1]["content"] == "test"


def test_chat_adapters_send_and_parse_json_http_requests() -> None:
    class FakeResponse:
        def __init__(self, content: bytes) -> None:
            self.content = content

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def read(self) -> bytes:
            return self.content

    ollama = OllamaLLM("http://localhost:11434", "local-model", 5)
    with patch(
        "studio.backends.llm.urllib.request.urlopen",
        return_value=FakeResponse(b'{"message":{"content":"{\\"action\\":\\"rest\\"}"}}'),
    ) as urlopen:
        assert ollama.generate({"response_format": "json"}) == '{"action":"rest"}'
        ollama_request = urlopen.call_args.args[0]
        assert ollama_request.full_url == "http://localhost:11434/api/chat"
        assert json.loads(ollama_request.data)["format"] == "json"
        assert json.loads(ollama_request.data)["options"]["num_predict"] == 512

    openai = OpenAICompatibleLLM(
        "https://example.test/v1",
        "test-key",
        "model",
        5,
    )
    with patch(
        "studio.backends.llm.urllib.request.urlopen",
        return_value=FakeResponse(
            b'{"choices":[{"message":{"content":"{\\"ok\\":true}"}}]}'
        ),
    ) as urlopen:
        assert openai.generate({"response_format": "json"}) == '{"ok":true}'
        openai_request = urlopen.call_args.args[0]
        assert openai_request.full_url == "https://example.test/v1/chat/completions"
        assert openai_request.get_header("Authorization") == "Bearer test-key"
        assert json.loads(openai_request.data)["response_format"] == {"type": "json_object"}
        assert json.loads(openai_request.data)["max_completion_tokens"] == 512


def test_openai_config_does_not_expose_or_hardcode_credentials(studio_root: Path) -> None:
    config_path = studio_root / "config.yaml"
    text = config_path.read_text(encoding="utf-8").replace("llm: stub", "llm: openai_compatible")
    config_path.write_text(text, encoding="utf-8")
    environment = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio",
            "--config",
            str(config_path),
            "doctor",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Set environment variable(s)" in result.stdout
    assert "secret-value" not in result.stdout


def test_groq_profile_configures_hosted_backend_without_a_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, _ = load_config(PROJECT_ROOT / "config.groq.yaml")
    monkeypatch.setenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    backend = create_llm_backend(config.backends)

    assert isinstance(backend, OpenAICompatibleLLM)
    assert backend.base_url == "https://api.groq.com/openai/v1"
    assert backend.model == "openai/gpt-oss-120b"
    assert backend.api_key == "test-key"


def test_diary_memory_and_consolidate_cli_commands(studio_root: Path) -> None:
    environment = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}

    def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "studio",
                "--config",
                str(studio_root / "config.yaml"),
                *arguments,
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    assert run_cli("init").returncode == 0
    reflect = run_cli("tick", "--once", "--force-action", "reflect")
    assert reflect.returncode == 0, reflect.stderr
    diary = run_cli("diary", "--last", "5")
    assert diary.returncode == 0, diary.stderr
    assert "reflection" in diary.stdout
    memory = run_cli("memory", "--query", "quiet forms", "--k", "5")
    assert memory.returncode == 0, memory.stderr
    assert memory.stdout.strip()
    consolidated = run_cli("consolidate")
    assert consolidated.returncode == 0, consolidated.stderr
    assert "Consolidated 3 memories" in consolidated.stdout


def test_ollama_sends_response_schema_and_think_flag() -> None:
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def read(self) -> bytes:
            return b'{"message":{"content":"{}"}}'

    schema = {"type": "object", "properties": {"action": {"enum": ["rest"]}}}
    ollama = OllamaLLM("http://localhost:11434", "qwen3:1.7b", 5, 1536, think=False)
    context = {
        "system_prompt": "Choose.",
        "response_format": "json",
        "response_schema": schema,
        "allowed_actions": [{"name": "rest"}],
    }
    with patch(
        "studio.backends.llm.urllib.request.urlopen", return_value=FakeResponse()
    ) as urlopen:
        ollama.generate(context)
    payload = json.loads(urlopen.call_args.args[0].data)
    assert payload["format"] == schema
    assert payload["think"] is False
    assert payload["options"]["num_predict"] == 1536
    user_message = json.loads(payload["messages"][1]["content"])
    assert user_message == {"allowed_actions": [{"name": "rest"}]}

    default = OllamaLLM("http://localhost:11434", "local-model", 5)
    with patch(
        "studio.backends.llm.urllib.request.urlopen", return_value=FakeResponse()
    ) as urlopen:
        default.generate({"response_format": "json"})
    payload = json.loads(urlopen.call_args.args[0].data)
    assert payload["format"] == "json"
    assert "think" not in payload


def test_decision_prompt_schema_lists_only_allowed_actions(studio_root: Path) -> None:
    scheduler = make_scheduler(studio_root)
    allowed = scheduler.allowed_actions()
    context = scheduler._decision_context(allowed)
    schema_actions = context["response_schema"]["properties"]["action"]["enum"]
    assert schema_actions == sorted(action.name for action in allowed)
    assert "develop" not in schema_actions  # no sketch exists yet


def test_tests_use_offline_backends_regardless_of_live_config(studio_root: Path) -> None:
    config, _ = load_config(studio_root / "config.yaml")
    assert (config.backends.llm, config.backends.vision) == ("stub", "stub")
    assert config.memory.backend == "stub"

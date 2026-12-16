"""`python -m studio` reruns itself with the project's .venv Python (where torch lives)."""

import sys

from studio.__main__ import NO_SWITCH_VARIABLE, venv_to_switch_to


def make_venv(root):
    python = root / ".venv" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    return python


def test_another_python_switches_to_the_project_venv(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(NO_SWITCH_VARIABLE, raising=False)
    python = make_venv(tmp_path)
    assert venv_to_switch_to(tmp_path) == python


def test_no_switch_inside_the_venv_without_one_or_when_told_not_to(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(NO_SWITCH_VARIABLE, raising=False)
    assert venv_to_switch_to(tmp_path) is None  # no .venv at all
    make_venv(tmp_path)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    assert venv_to_switch_to(tmp_path) is None  # already running in it
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "elsewhere"))
    monkeypatch.setenv(NO_SWITCH_VARIABLE, "1")
    assert venv_to_switch_to(tmp_path) is None  # the relaunched process stays put

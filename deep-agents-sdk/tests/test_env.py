"""Precedence between ``.env`` and the ambient environment."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from deep_agents_sdk.core import env


def _write_env(tmp_path: Path, body: str, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text(body)
    monkeypatch.setattr(env, "ENV_DIR", tmp_path)


@pytest.mark.unit
def test_load_env_overrides_a_conflicting_shell_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AGENT_TEST_SETTING", "https://stale.example.com")
    _write_env(tmp_path, "AGENT_TEST_SETTING=https://api.smith.langchain.com\n", monkeypatch)

    env.load_env()

    assert os.environ["AGENT_TEST_SETTING"] == "https://api.smith.langchain.com"


@pytest.mark.unit
def test_load_env_keeps_ambient_keys_absent_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AMBIENT_KEY", "from-shell")
    _write_env(tmp_path, "AGENT_TEST_SETTING=https://api.smith.langchain.com\n", monkeypatch)

    env.load_env()

    assert os.environ["AMBIENT_KEY"] == "from-shell"


@pytest.mark.unit
def test_load_env_logs_the_keys_it_overrode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("AGENT_TEST_SETTING", "https://stale.example.com")
    _write_env(tmp_path, "AGENT_TEST_SETTING=https://api.smith.langchain.com\n", monkeypatch)

    with caplog.at_level("INFO"):
        env.load_env()

    assert "AGENT_TEST_SETTING" in caplog.text


@pytest.mark.unit
def test_load_env_is_a_noop_without_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENT_TEST_SETTING", "https://only.example.com")
    monkeypatch.setattr(env, "ENV_DIR", tmp_path)

    env.load_env()

    assert os.environ["AGENT_TEST_SETTING"] == "https://only.example.com"

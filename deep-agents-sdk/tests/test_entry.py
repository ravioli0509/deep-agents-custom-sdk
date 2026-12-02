"""Each agent runs from its own entry module; the SDK takes its home and plugin from it."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from deep_agents_sdk.core import cli, entry
from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin

PLUGIN = DomainPlugin(name="fake")


@pytest.fixture
def captured(monkeypatch):
    calls: list[tuple[list[str] | None, DomainPlugin]] = []

    def fake_main(argv=None, *, plugin=DEFAULT_PLUGIN):
        calls.append((argv, plugin))
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.delenv("AGENT_HOME", raising=False)
    monkeypatch.delenv(entry.ENTRY_ENV, raising=False)
    return calls


def _entry_module(monkeypatch, name: str, **attributes: object) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


class TestRun:
    @pytest.mark.unit
    def test_it_sets_the_home_and_passes_the_plugin(self, captured, tmp_path):
        assert entry.run(home=tmp_path, plugin=PLUGIN, argv=["serve"]) == 0

        assert captured == [(["serve"], PLUGIN)]

        assert os.environ["AGENT_HOME"] == str(tmp_path)

    @pytest.mark.unit
    def test_an_agent_home_already_set_wins(self, captured, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENT_HOME", "/deployed/agent")
        entry.run(home=tmp_path, argv=["serve"])

        assert os.environ["AGENT_HOME"] == "/deployed/agent"
        assert captured == [(["serve"], DEFAULT_PLUGIN)]

    @pytest.mark.unit
    def test_it_records_the_entry_module_for_reload_workers(self, captured, monkeypatch):
        main = types.ModuleType("__main__")
        main.__spec__ = types.SimpleNamespace(name="fake_agent.__main__")  # type: ignore[assignment]
        monkeypatch.setitem(sys.modules, "__main__", main)

        entry.run(home=Path("."), argv=["serve"])

        assert os.environ[entry.ENTRY_ENV] == "fake_agent.__main__"


class TestEntryPlugin:
    @pytest.mark.unit
    def test_no_entry_module_is_the_default(self, monkeypatch):
        monkeypatch.delenv(entry.ENTRY_ENV, raising=False)
        assert entry.entry_plugin() is DEFAULT_PLUGIN

    @pytest.mark.unit
    def test_a_reload_worker_finds_the_plugin_again(self, monkeypatch):
        _entry_module(monkeypatch, "fake_agent_main", PLUGIN=PLUGIN)
        monkeypatch.setenv(entry.ENTRY_ENV, "fake_agent_main")
        assert entry.entry_plugin() is PLUGIN

    @pytest.mark.unit
    def test_an_entry_module_without_a_plugin_is_the_default(self, monkeypatch):
        _entry_module(monkeypatch, "plain_agent_main", PLUGIN=None)
        monkeypatch.setenv(entry.ENTRY_ENV, "plain_agent_main")
        assert entry.entry_plugin() is DEFAULT_PLUGIN

    @pytest.mark.unit
    def test_a_plugin_of_the_wrong_type_is_refused(self, monkeypatch):
        _entry_module(monkeypatch, "bad_agent_main", PLUGIN="not a plugin")
        monkeypatch.setenv(entry.ENTRY_ENV, "bad_agent_main")
        with pytest.raises(TypeError, match="not a DomainPlugin"):
            entry.entry_plugin()

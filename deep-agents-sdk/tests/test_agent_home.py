"""Which agent a process is: ``AGENT_HOME`` and ``AGENT_CONFIG_NAME``."""

from __future__ import annotations

import pytest

from deep_agents_sdk.utils.agent_home import agent_config_name, agent_home


class TestAgentHome:
    @pytest.mark.unit
    def test_defaults_to_the_working_directory(self, monkeypatch, tmp_path):
        monkeypatch.delenv("AGENT_HOME", raising=False)
        monkeypatch.chdir(tmp_path)
        assert agent_home() == tmp_path.resolve()

    @pytest.mark.unit
    def test_a_relative_home_resolves_against_the_working_directory(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("AGENT_HOME", "agents/box")
        assert agent_home() == tmp_path.resolve() / "agents" / "box"

    @pytest.mark.unit
    def test_the_config_name_follows_the_home_directory(self, monkeypatch, tmp_path):
        monkeypatch.delenv("AGENT_CONFIG_NAME", raising=False)
        monkeypatch.setenv("AGENT_HOME", str(tmp_path / "agents" / "customer-support"))
        assert agent_config_name() == "customer-support-agent"
        monkeypatch.setenv("AGENT_CONFIG_NAME", "custom")
        assert agent_config_name() == "custom"

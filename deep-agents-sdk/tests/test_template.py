"""The copy-and-run template agent keeps working against the SDK it is copied from."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

from deep_agents_sdk.config import load_config
from deep_agents_sdk.core.agent_card import build_agent_card
from deep_agents_sdk.integrations.deepagents.prompts import (
    clear_prompt_cache,
    prompt_context,
    render_prompt,
)
from deep_agents_sdk.models import CudPlan
from deep_agents_sdk.plugin import DomainPlugin

TEMPLATE = Path(__file__).resolve().parents[2] / "template"


@pytest.fixture(autouse=True)
def _as_the_template(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_SONNET_MODEL_ID", "claude-sonnet-5")
    monkeypatch.setenv("AGENT_HOME", str(TEMPLATE))
    monkeypatch.setenv("AGENT_CONFIG_NAME", "my-agent")
    clear_prompt_cache()
    yield
    clear_prompt_cache()


class TestTemplate:
    @pytest.mark.unit
    def test_its_config_loads(self):
        config = load_config("local")

        assert config.name == "my-agent"
        assert config.agent.mutations == "change_set"
        assert config.agent.products == ("wikipedia", "notion")
        assert [(s.product, s.url) for s in config.mcp.servers] == [
            ("wikipedia", "http://localhost:8200/mcp"),
            ("notion", "http://localhost:8201/mcp"),
        ]

    @pytest.mark.unit
    def test_it_runs_on_the_sdk_default_prompts(self):
        config = load_config("local")
        context = prompt_context(config.name, config.agent.products)

        coordinator = render_prompt("coordinator", **context)
        investigator = render_prompt("investigator", **context)
        mutator = render_prompt("mutator", **context, tool_catalog="- someWriteTool")

        assert not (TEMPLATE / "config" / "prompts").exists()
        assert "wikipedia, notion" in coordinator.system_prompt
        assert investigator.description
        assert mutator.description
        assert "- someWriteTool" in mutator.system_prompt
        assert "{{" not in mutator.system_prompt

    @pytest.mark.unit
    def test_its_card_is_served_from_the_configured_port(self):
        card = build_agent_card(load_config("local"))

        assert card.name == "my-agent"
        assert card.supported_interfaces[0].url == "http://localhost:8110/a2a/"

    @pytest.mark.unit
    def test_its_entry_point_names_its_home_and_plugin(self, monkeypatch):
        # Undone on teardown: the entry module sets the config name when imported.
        monkeypatch.setenv("AGENT_CONFIG_NAME", "unset-me")
        monkeypatch.delenv("AGENT_CONFIG_NAME")
        monkeypatch.syspath_prepend(str(TEMPLATE))
        for name in [m for m in sys.modules if m == "my_agent" or m.startswith("my_agent.")]:
            monkeypatch.delitem(sys.modules, name)

        entry = importlib.import_module("my_agent.__main__")

        assert entry.HOME == TEMPLATE
        assert isinstance(entry.PLUGIN, DomainPlugin)
        assert entry.PLUGIN.plan_model is CudPlan
        assert os.environ["AGENT_CONFIG_NAME"] == "my-agent"
        for name in [m for m in sys.modules if m == "my_agent" or m.startswith("my_agent.")]:
            monkeypatch.delitem(sys.modules, name)

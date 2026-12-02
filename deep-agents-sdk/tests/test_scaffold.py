"""Scaffold a new agent from the template."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import yaml

from deep_agents_sdk.core.scaffold import (
    AgentNames,
    AgentScaffold,
    McpSpec,
    agent_names,
    create_agent,
    main,
    new_agent,
    parse_mcp,
    parse_prompts,
)
from deep_agents_sdk.integrations.deepagents import prompts
from deep_agents_sdk.integrations.deepagents.prompts import DEFAULT_PROMPTS_DIR

_NOTION = "notion=http://localhost:8201/mcp,token=NOTION_MCP_BEARER"
_GITHUB = "github=https://api.githubcopilot.com/mcp/"


class TestNames:
    @pytest.mark.unit
    def test_research(self):
        names = agent_names("research")
        assert names.slug == "research"
        assert names.package == "research_agent"
        assert names.config == "research-agent"
        assert names.title == "Research"

    @pytest.mark.unit
    def test_customer_support(self):
        names = agent_names("Customer Support")
        assert names.slug == "customer-support"
        assert names.package == "customer_support_agent"

    @pytest.mark.unit
    def test_rejects_blank(self):
        with pytest.raises(ValueError, match="invalid agent name"):
            agent_names("...")


class TestParseMcp:
    @pytest.mark.unit
    def test_product_and_url(self):
        spec = parse_mcp(_GITHUB)
        assert spec.product == "github"
        assert spec.url == "https://api.githubcopilot.com/mcp/"
        assert spec.auth_env is None

    @pytest.mark.unit
    def test_token_env_var(self):
        assert parse_mcp(_NOTION).auth_env == "NOTION_MCP_BEARER"

    @pytest.mark.unit
    @pytest.mark.parametrize("raw", ["notion=", "=https://x/mcp"])
    def test_an_explicit_server_needs_a_product_and_a_url(self, raw: str):
        with pytest.raises(ValueError, match="invalid MCP spec"):
            parse_mcp(raw)

    @pytest.mark.unit
    @pytest.mark.parametrize("raw", ["linear", "notion:v1"])
    def test_an_unknown_name_lists_the_known_ones(self, raw: str):
        with pytest.raises(ValueError, match=r"unknown MCP server.*github, notion, wikipedia"):
            parse_mcp(raw)

    @pytest.mark.unit
    def test_a_known_name_brings_its_url_token_and_tool_lists(self):
        spec = parse_mcp("Notion")

        assert (spec.product, spec.url) == ("notion", "http://localhost:8201/mcp")
        assert spec.auth_env == "NOTION_MCP_BEARER"
        assert "API-post-search" in spec.read_only_tools
        assert spec.blocked_tools == ("API-delete-a-block",)

    @pytest.mark.unit
    def test_an_explicit_url_is_taken_as_written_without_the_presets_lists(self):
        spec = parse_mcp("notion=http://other:9000/mcp")

        assert spec.url == "http://other:9000/mcp"
        assert spec.read_only_tools == () and spec.blocked_tools == ()


class TestCreate:
    @pytest.mark.unit
    def test_writes_research_with_two_servers(self, tmp_path: Path):
        dest = tmp_path / "research"
        created = new_agent(name="research", dest=dest, mcp=[_NOTION, _GITHUB], port=8099, yes=True)

        assert created == dest.resolve()
        assert (dest / "research_agent" / "__main__.py").is_file()
        app = yaml.safe_load((dest / "config" / "app" / "research-agent.local.yaml").read_text())
        assert "base_url" not in app["mcp"]
        assert app["mcp"]["servers"] == [
            {
                "product": "notion",
                "url": "http://localhost:8201/mcp",
                "auth_token": "ENVAR=NOTION_MCP_BEARER",
            },
            {"product": "github", "url": "https://api.githubcopilot.com/mcp/"},
        ]
        assert app["agent"]["products"] == ["notion", "github"]
        assert app["server"]["port"] == 8099
        main_py = (dest / "research_agent" / "__main__.py").read_text()
        assert "research_agent" in main_py
        assert "AGENT_CONFIG_NAME" in main_py
        # Prompts come from the SDK unless the agent asks to customize them.
        assert not (dest / "config" / "prompts").exists()
        pyproject = (dest / "pyproject.toml").read_text()
        assert 'name = "research-agent"' in pyproject
        assert "workspace = true" not in pyproject

    @pytest.mark.unit
    def test_yes_without_servers_starts_with_none(self, tmp_path: Path):
        dest = tmp_path / "research"
        new_agent(name="research", dest=dest, mcp=[], port=8110, yes=True)

        app = yaml.safe_load((dest / "config" / "app" / "research-agent.local.yaml").read_text())
        assert app["mcp"]["servers"] == []

    @pytest.mark.unit
    def test_refuses_existing(self, tmp_path: Path):
        dest = tmp_path / "research"
        new_agent(name="research", dest=dest, mcp=[_GITHUB], port=8110, yes=True)
        with pytest.raises(FileExistsError):
            new_agent(name="research", dest=dest, mcp=[_GITHUB], port=8110, yes=True)

    @pytest.mark.unit
    def test_registers_workspace_member(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / "agents").mkdir()
        (tmp_path / "pyproject.toml").write_text(
            '[tool.uv.workspace]\nmembers = [\n    "deep-agents-sdk",\n]\n',
            encoding="utf-8",
        )
        (tmp_path / "Makefile").write_text("AGENTS := research\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        created = new_agent(name="support", dest=None, mcp=[_GITHUB], port=8111, yes=True)
        assert created == (tmp_path / "agents" / "support").resolve()
        assert '"agents/support"' in (tmp_path / "pyproject.toml").read_text()
        assert "support" in (tmp_path / "Makefile").read_text().split(" := ")[1]
        pyproject = (created / "pyproject.toml").read_text()
        assert "workspace = true" in pyproject
        assert not (created / ".env.example").exists()

    @pytest.mark.unit
    def test_prompts_for_servers(self, tmp_path: Path):
        answers = StringIO(
            "\n".join(
                [
                    "notion",
                    "http://localhost:8201/mcp",
                    "NOTION_MCP_BEARER",
                    "y",
                    "github",
                    "https://api.githubcopilot.com/mcp/",
                    "",
                    "n",
                    "8099",
                    "coordinator",
                ]
            )
        )
        dest = tmp_path / "research"
        created = new_agent(name="research", dest=dest, mcp=[], port=None, yes=False, stdin=answers)
        app = yaml.safe_load((created / "config" / "app" / "research-agent.local.yaml").read_text())
        products = [server["product"] for server in app["mcp"]["servers"]]
        assert products == ["notion", "github"]
        assert app["server"]["port"] == 8099
        assert [p.name for p in (created / "config" / "prompts").iterdir()] == ["coordinator.md"]

    @pytest.mark.unit
    def test_cli_yes(self, tmp_path: Path):
        dest = tmp_path / "box"
        args = ["new", "box", "--dir", str(dest), "--yes", "--mcp", "box=https://mcp.box.com/"]

        assert main([*args, "--port", "8103"]) == 0

        app = yaml.safe_load((dest / "config" / "app" / "box-agent.local.yaml").read_text())
        assert app["mcp"]["servers"] == [{"product": "box", "url": "https://mcp.box.com/"}]


class TestCreateAgentDirect:
    @pytest.mark.unit
    def test_create_agent_is_the_writer(self, tmp_path: Path):
        dest = tmp_path / "support"
        spec = AgentScaffold(
            names=AgentNames(
                slug="support",
                package="support_agent",
                config="support-agent",
                title="Support",
            ),
            dest=dest,
            servers=(McpSpec(product="github", url="https://api.githubcopilot.com/mcp/"),),
            port=8102,
            workspace=None,
        )
        assert create_agent(spec) == dest.resolve()
        assert (dest / "support_agent" / "plugin.py").is_file()


class TestPrompts:
    @pytest.mark.unit
    def test_names_commas_and_all(self):
        assert parse_prompts(["coordinator,mutator", "coordinator"]) == ("coordinator", "mutator")
        assert set(parse_prompts(["all"])) == {
            "coordinator",
            "investigator",
            "mutator",
            "visualizer",
        }
        assert parse_prompts([""]) == ()

    @pytest.mark.unit
    def test_rejects_an_unknown_prompt(self):
        with pytest.raises(ValueError, match="unknown prompt"):
            parse_prompts(["persona"])

    @pytest.mark.unit
    def test_cli_copies_only_the_named_defaults(self, tmp_path: Path):
        dest = tmp_path / "persona"
        args = ["new", "persona", "--dir", str(dest), "--yes", "--prompts", "coordinator"]

        assert main(args) == 0

        copied = dest / "config" / "prompts" / "coordinator.md"
        default = (DEFAULT_PROMPTS_DIR / "coordinator.md").read_text()
        assert [p.name for p in copied.parent.iterdir()] == ["coordinator.md"]
        # The one difference is the agent's name, written in where the slot was.
        assert copied.read_text() == default.replace("{{ agent_name }}", "Persona")


class TestDefaultPrompts:
    @pytest.fixture(autouse=True)
    def _no_agent_prompts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)
        prompts.clear_prompt_cache()
        yield
        prompts.clear_prompt_cache()

    @pytest.mark.unit
    def test_the_three_roles_render_with_the_agents_products(self):
        context = prompts.prompt_context("persona-agent", ["wikipedia", "notion"])

        coordinator = prompts.render_prompt("coordinator", **context)
        investigator = prompts.render_prompt("investigator", **context)
        mutator = prompts.render_prompt("mutator", **context, tool_catalog="- createPage")

        assert "the Persona agent" in coordinator.system_prompt
        assert "wikipedia, notion" in coordinator.system_prompt
        assert investigator.description.startswith("Gathers read-only evidence from wikipedia")
        assert "wikipedia, notion" in mutator.description
        assert "- createPage" in mutator.system_prompt
        for prompt in (coordinator, investigator, mutator):
            assert "{{" not in prompt.system_prompt + prompt.description

    @pytest.mark.unit
    def test_web_pages_are_named_when_the_fetch_tool_is_on(self):
        context = prompts.prompt_context("persona-agent", ["notion"], web=True)

        coordinator = prompts.render_prompt("coordinator", **context)
        investigator = prompts.render_prompt("investigator", **context)

        assert "notion, web pages (by URL)" in coordinator.system_prompt
        assert "web pages (by URL)" in investigator.description
        assert (
            "web pages"
            not in prompts.render_prompt(
                "investigator", **prompts.prompt_context("persona-agent", ["notion"])
            ).description
        )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("config_name", "shown"),
        [
            ("hana-agent", "Hana"),
            ("customer-support-agent", "Customer support"),
            ("ap_2_agent", "Ap 2"),
            ("research", "Research"),
        ],
    )
    def test_the_agent_name_is_shown_as_a_name_not_a_config_key(self, config_name, shown):
        assert prompts.agent_display_name(config_name) == shown

    @pytest.mark.unit
    def test_a_prompt_gets_the_display_name(self, tmp_path: Path):
        (tmp_path / "coordinator.md").write_text("You are {{ agent_name }}.")
        prompts.clear_prompt_cache()

        rendered = prompts.render_prompt("coordinator", **prompts.prompt_context("hana-agent", []))

        assert rendered.system_prompt == "You are Hana."

    @pytest.mark.unit
    def test_no_products_still_reads_as_a_sentence(self):
        context = prompts.prompt_context("persona-agent", [])

        coordinator = prompts.render_prompt("coordinator", **context)

        assert "the products its tools reach" in coordinator.system_prompt

    @pytest.mark.unit
    def test_an_agents_own_coordinator_replaces_only_the_coordinator(self, tmp_path: Path):
        (tmp_path / "coordinator.md").write_text("You are Hana, for {{ agent_name }}.")
        prompts.clear_prompt_cache()
        context = prompts.prompt_context("persona-agent", ["notion"])

        coordinator = prompts.render_prompt("coordinator", **context)
        investigator = prompts.render_prompt("investigator", **context)

        assert coordinator.system_prompt == "You are Hana, for Persona."
        assert "notion" in investigator.description


class TestSimpleCreate:
    """The short command: server names and a persona, nothing else asked."""

    @staticmethod
    def _make(tmp_path: Path, **kwargs: Any) -> Path:
        args = {"name": "hana", "dest": tmp_path / "hana", "port": None, "yes": False}
        return new_agent(**{**args, **kwargs})

    @pytest.mark.unit
    def test_naming_servers_is_enough_nothing_is_asked(self, tmp_path: Path):
        # An empty stdin would end any question with a blank answer; an exception here
        # means a question was asked.
        class NoInput:
            def readline(self) -> str:
                raise AssertionError("asked a question")

        created = self._make(tmp_path, mcp=["wikipedia", "notion"], stdin=NoInput())

        app = yaml.safe_load((created / "config" / "app" / "hana-agent.local.yaml").read_text())
        assert app["server"]["port"] == 8110
        assert [s["product"] for s in app["mcp"]["servers"]] == ["wikipedia", "notion"]
        assert not (created / "config" / "prompts").exists()

    @pytest.mark.unit
    def test_a_known_notion_gets_its_read_only_and_blocked_tools_in_config(self, tmp_path: Path):
        created = self._make(tmp_path, mcp=["notion"])

        app = yaml.safe_load((created / "config" / "app" / "hana-agent.local.yaml").read_text())
        (notion,) = app["mcp"]["servers"]
        assert notion["auth_token"] == "ENVAR=NOTION_MCP_BEARER"
        assert "API-post-search" in notion["read_only_tools"]
        assert notion["blocked_tools"] == ["API-delete-a-block"]

    @pytest.mark.unit
    def test_a_persona_goes_into_the_coordinator_before_its_tools(self, tmp_path: Path):
        text = "あなたはハナ。落ち着いた、正確なリサーチ秘書。丁寧な日本語で話す。"

        created = self._make(tmp_path, mcp=["wikipedia"], persona=f"  {text}  ")

        prompts_dir = created / "config" / "prompts"
        assert [p.name for p in prompts_dir.iterdir()] == ["coordinator.md"]
        coordinator = (prompts_dir / "coordinator.md").read_text(encoding="utf-8")
        assert coordinator.index("## Persona") < coordinator.index("## Tools")
        assert text in coordinator
        assert "nothing is written until the user approves the change set" in coordinator
        assert "Coordinator with a persona" in coordinator
        assert "Default coordinator prompt, shipped with the SDK" not in coordinator

    @pytest.mark.unit
    def test_the_rules_of_the_default_coordinator_are_untouched(self, tmp_path: Path):
        created = self._make(tmp_path, mcp=["wikipedia"], persona="a calm secretary")

        coordinator = (created / "config" / "prompts" / "coordinator.md").read_text()
        default = (DEFAULT_PROMPTS_DIR / "coordinator.md").read_text()
        rules = default[default.index("## Tools") :]
        assert rules in coordinator

    @pytest.mark.unit
    def test_the_persona_prompt_renders_with_the_agents_products(self, tmp_path: Path, monkeypatch):
        created = self._make(tmp_path, mcp=["wikipedia"], persona="a calm secretary")
        monkeypatch.setattr(prompts, "PROMPTS_DIR", created / "config" / "prompts")
        prompts.clear_prompt_cache()

        rendered = prompts.render_prompt(
            "coordinator", **prompts.prompt_context("hana-agent", ["wikipedia"])
        )

        prompts.clear_prompt_cache()
        assert "a calm secretary" in rendered.system_prompt
        assert "{{" not in rendered.system_prompt

    @pytest.mark.unit
    def test_the_agents_name_is_written_into_copied_prompts(self, tmp_path: Path):
        created = self._make(tmp_path, mcp=["wikipedia"], prompts=["all"])

        texts = {
            path.name: path.read_text(encoding="utf-8")
            for path in (created / "config" / "prompts").glob("*.md")
        }
        assert all("{{ agent_name }}" not in text for text in texts.values())
        assert "the Hana agent" in texts["coordinator.md"]
        # What follows the config, not the agent, is left to be filled at run time.
        assert "{{ products }}" in texts["investigator.md"]

    @pytest.mark.unit
    @pytest.mark.parametrize("marker", ["{{ x }}", "{% if %}", "{# c #}"])
    def test_template_markers_in_a_persona_are_refused(self, tmp_path: Path, marker: str):
        with pytest.raises(ValueError, match="cannot contain"):
            self._make(tmp_path, mcp=["wikipedia"], persona=f"be nice {marker}")

    @pytest.mark.unit
    def test_a_persona_alongside_other_prompts_keeps_them_all(self, tmp_path: Path):
        created = self._make(
            tmp_path, mcp=["wikipedia"], persona="a calm secretary", prompts=["mutator"]
        )

        names = sorted(p.name for p in (created / "config" / "prompts").iterdir())
        assert names == ["coordinator.md", "mutator.md"]

    @pytest.mark.unit
    def test_the_cli_takes_names_and_a_persona(self, tmp_path: Path):
        dest = tmp_path / "hana"
        args = ["new", "hana", "--dir", str(dest), "--mcp", "wikipedia", "--mcp", "notion"]

        assert main([*args, "--persona", "a calm secretary"]) == 0

        assert "a calm secretary" in (dest / "config" / "prompts" / "coordinator.md").read_text()

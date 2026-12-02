"""Build the A2A agent card from the agent's card config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils import TransportProtocol

from deep_agents_sdk.config import AppConfig
from deep_agents_sdk.config.loader import replace_envars
from deep_agents_sdk.utils.agent_home import agent_config_name, agent_home


def card_path() -> Path:
    """Return this agent's card config."""
    return agent_home() / "config" / f"{agent_config_name()}.a2a.yaml"


def load_card_config() -> dict[str, Any]:
    """Read the card config, resolving ``ENVAR=`` placeholders."""
    path = card_path()
    if not path.is_file():
        msg = f"no agent card config at {path}"
        raise FileNotFoundError(msg)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    resolved = replace_envars(raw)
    return dict(resolved.get("agent_card") or {})


def _skills(entries: list[dict[str, Any]]) -> list[AgentSkill]:
    """Build skills from the card config."""
    return [
        AgentSkill(
            id=str(entry.get("id", "")),
            name=str(entry.get("name", "")),
            description=str(entry.get("description", "")),
            tags=[str(tag) for tag in entry.get("tags") or []],
            examples=[str(example) for example in entry.get("examples") or []],
            input_modes=[str(mode) for mode in entry.get("input_modes") or []],
            output_modes=[str(mode) for mode in entry.get("output_modes") or []],
        )
        for entry in entries
    ]


def build_agent_card(config: AppConfig) -> AgentCard:
    """Build the served agent card."""
    card = load_card_config()
    url = f"{config.server.public_url.rstrip('/')}{config.server.rpc_path}"
    capabilities = card.get("capabilities") or {}

    return AgentCard(
        name=str(card.get("name", config.name)),
        description=str(card.get("description", "")),
        version=str(card.get("version", config.server.agent_version)),
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.JSONRPC.value,
                protocol_version=str(
                    (card.get("supported_interfaces") or [{}])[0].get("protocol_version", "1.0")
                ),
            )
        ],
        capabilities=AgentCapabilities(
            streaming=bool(capabilities.get("streaming", True)),
            push_notifications=bool(capabilities.get("push_notifications", False)),
            extended_agent_card=bool(card.get("supportsAuthenticatedExtendedCard", False)),
        ),
        default_input_modes=[str(m) for m in card.get("default_input_modes") or []],
        default_output_modes=[str(m) for m in card.get("default_output_modes") or []],
        skills=_skills(list(card.get("skills") or [])),
    )

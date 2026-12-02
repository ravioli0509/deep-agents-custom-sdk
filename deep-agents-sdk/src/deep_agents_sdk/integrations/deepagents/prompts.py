"""Load Jinja2-templated markdown prompts from ``config/prompts/``.

The SDK ships a default for every prompt it renders. An agent overrides one by
adding a file of the same name to its own ``config/prompts/``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jinja2 import StrictUndefined, Template

from deep_agents_sdk.utils.agent_home import agent_home

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "default_prompts"
"""Prompts the SDK ships. An agent's own file of the same name wins."""

PROMPTS_DIR: Path | None = None
"""Override for tests; otherwise ``<AGENT_HOME>/config/prompts``."""


def _prompts_dir() -> Path:
    """Return the directory this agent's prompts are read from."""
    return PROMPTS_DIR or agent_home() / "config" / "prompts"


_FRONTMATTER_FENCE = "---"


@dataclass(frozen=True)
class AgentPrompt:
    """One agent's rendered system prompt and its tool-facing description."""

    system_prompt: str
    description: str


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Separate optional YAML frontmatter from the markdown body."""
    if not text.startswith(f"{_FRONTMATTER_FENCE}\n"):
        return {}, text
    closing = text.find(f"\n{_FRONTMATTER_FENCE}\n", len(_FRONTMATTER_FENCE))
    if closing == -1:
        msg = "prompt frontmatter opened with '---' but was never closed"
        raise ValueError(msg)
    raw = text[len(_FRONTMATTER_FENCE) + 1 : closing]
    body = text[closing + len(_FRONTMATTER_FENCE) + 2 :]
    parsed = yaml.safe_load(raw) or {}
    if not isinstance(parsed, dict):
        msg = "prompt frontmatter must be a mapping"
        raise TypeError(msg)
    return parsed, body


@lru_cache(maxsize=16)
def _raw_prompt(name: str) -> tuple[dict[str, Any], str]:
    """Read and cache one prompt file."""
    path = _prompts_dir() / f"{name}.md"
    if not path.is_file():
        path = DEFAULT_PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        msg = f"no prompt file at {_prompts_dir() / f'{name}.md'}"
        raise FileNotFoundError(msg)
    frontmatter, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    if not body.strip():
        msg = f"prompt file {path} has an empty body"
        raise ValueError(msg)
    return frontmatter, body


def agent_display_name(config_name: str) -> str:
    """The name to say aloud: ``hana-agent`` becomes Hana."""
    stem = re.sub(r"[-_]agent$", "", config_name.strip())
    words = " ".join(stem.replace("_", " ").replace("-", " ").split())
    return words[:1].upper() + words[1:] if words else config_name


def prompt_context(
    agent_name: str, products: Sequence[str], *, web: bool = False
) -> dict[str, str]:
    """Variables every prompt can use: ``{{ agent_name }}`` and ``{{ products }}``.

    ``{{ agent_name }}`` is the agent's display name (see :func:`agent_display_name`).
    ``{{ products }}`` names what the agent can read, so the coordinator knows what
    to delegate: the products' names, plus web pages when the fetch tool is on.
    """
    sources = list(products) + (["web pages (by URL)"] if web else [])
    listed = ", ".join(sources) if sources else "the products its tools reach"
    return {"agent_name": agent_display_name(agent_name), "products": listed}


def render_prompt(name: str, **context: Any) -> AgentPrompt:
    """Render one prompt and its frontmatter ``description``."""
    frontmatter, body = _raw_prompt(name)
    rendered = Template(body, undefined=StrictUndefined).render(**context)
    raw_description = str(frontmatter.get("description", ""))
    description = Template(raw_description, undefined=StrictUndefined).render(**context)
    return AgentPrompt(system_prompt=rendered.strip(), description=" ".join(description.split()))


def clear_prompt_cache() -> None:
    """Drop cached prompt files. Intended for tests."""
    _raw_prompt.cache_clear()

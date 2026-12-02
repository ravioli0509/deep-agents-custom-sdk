"""Find the agents the REPL can talk to, and read their cards.

Sources, in order: ``--agent`` arguments, ``DEEP_AGENTS_URLS``, then the local
config of every agent in this workspace (or the standalone project in cwd).
Any other URL can still be reached at runtime with ``/agent <url>``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml
from a2a.client import A2ACardResolver
from a2a.types import AgentCard

URLS_ENV = "DEEP_AGENTS_URLS"
"""Comma-separated ``name=url`` or bare ``url`` entries."""


@dataclass(frozen=True, slots=True)
class AgentTarget:
    """One agent the REPL can switch to."""

    name: str
    url: str
    source: str


def _name_from_url(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc or url


def parse_target(raw: str, *, source: str) -> AgentTarget:
    """Parse ``name=url`` or a bare ``url``."""
    text = raw.strip()
    if "=" in text.split("://", 1)[0]:
        name, url = text.split("=", 1)
        name, url = name.strip(), url.strip()
    else:
        name, url = "", text
    if not url.startswith(("http://", "https://")):
        msg = f"agent URL must start with http:// or https://: {raw!r}"
        raise ValueError(msg)
    url = url.rstrip("/")
    return AgentTarget(name=name or _name_from_url(url), url=url, source=source)


def _workspace_root(start: Path) -> Path | None:
    for parent in [start, *start.parents]:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file() and "[tool.uv.workspace]" in pyproject.read_text(encoding="utf-8"):
            return parent
    return None


def _local_url(config_path: Path) -> tuple[str, str] | None:
    """Return ``(name, url)`` from one ``*.local.yaml`` app config."""
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(raw, dict):
        return None
    server = raw.get("server") or {}
    url = str(server.get("public_url") or "")
    if not url.startswith(("http://", "https://")):
        port = server.get("port")
        if not isinstance(port, int):
            return None
        url = f"http://localhost:{port}"
    return str(raw.get("name") or config_path.parent.parent.parent.name), url.rstrip("/")


def _from_configs(base: Path, pattern: str) -> list[AgentTarget]:
    found: list[AgentTarget] = []
    for path in sorted(base.glob(pattern)):
        entry = _local_url(path)
        if entry is not None:
            found.append(AgentTarget(name=entry[0], url=entry[1], source="local config"))
    return found


def project_agents(home: Path) -> list[AgentTarget]:
    """The agent whose ``config/`` lives at *home*."""
    return _from_configs(home.resolve(), "config/app/*.local.yaml")


def local_agents(start: Path) -> list[AgentTarget]:
    """Agents whose local config lives under this workspace or project."""
    start = start.resolve()
    base = _workspace_root(start) or start
    return _from_configs(base, "agents/*/config/app/*.local.yaml") + project_agents(base)


def discover_agents(
    explicit: list[str], *, cwd: Path | None = None, home: Path | None = None
) -> list[AgentTarget]:
    """Every known agent, first source wins on a duplicate URL.

    *home* is the agent the REPL was started from; it comes right after ``--agent``.
    """
    candidates = [parse_target(raw, source="--agent") for raw in explicit]
    if home is not None:
        candidates += project_agents(home)
    candidates += [
        parse_target(raw, source=URLS_ENV)
        for raw in os.environ.get(URLS_ENV, "").split(",")
        if raw.strip()
    ]
    candidates += local_agents(cwd or Path.cwd())
    seen: set[str] = set()
    unique: list[AgentTarget] = []
    for target in candidates:
        if target.url in seen:
            continue
        seen.add(target.url)
        unique.append(target)
    return unique


async def fetch_card(http: httpx.AsyncClient, url: str) -> AgentCard:
    """Fetch the agent card at ``<url>/.well-known/agent-card.json``."""
    return await A2ACardResolver(http, url).get_agent_card()

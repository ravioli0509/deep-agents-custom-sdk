"""Skill text loaded once from disk and placed in a system prompt."""

from __future__ import annotations

import re
from pathlib import Path

from deep_agents_sdk.utils.agent_home import agent_home

SKILLS_DIR: Path | None = None
"""Override for tests; otherwise ``<AGENT_HOME>/skills``."""

_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONTMATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)


def skill_text(*names: str) -> str:
    """Return the instruction bodies for *names*, in order."""
    parts: list[str] = []
    for name in names:
        if _NAME.fullmatch(name) is None:
            msg = f"invalid skill name: {name!r}"
            raise ValueError(msg)
        raw = ((SKILLS_DIR or agent_home() / "skills") / name / "SKILL.md").read_text(
            encoding="utf-8"
        )
        body = _FRONTMATTER.sub("", raw, count=1).strip()
        parts.append(body)
    return "\n\n".join(parts)

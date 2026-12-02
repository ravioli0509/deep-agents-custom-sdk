"""Local chat sessions: one JSON file per A2A context under ``.chat/sessions``.

The transcript is for the user. The agent keeps its own state per ``context_id``,
so resuming a session only continues the conversation while the agent that
served it still holds that thread (an in-memory checkpointer forgets on restart).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHAT_DIR_ENV = "DEEP_AGENTS_CHAT_DIR"
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def chat_dir() -> Path:
    """Where sessions live: ``$DEEP_AGENTS_CHAT_DIR`` or ``./.chat``."""
    configured = os.environ.get(CHAT_DIR_ENV, "").strip()
    return Path(configured).expanduser() if configured else Path.cwd() / ".chat"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class ChatSession:
    """One conversation with one agent."""

    id: str
    agent_url: str
    agent_name: str
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    messages: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def new(cls, *, agent_url: str, agent_name: str) -> ChatSession:
        """Start a session on a fresh context id."""
        return cls(id=str(uuid.uuid4()), agent_url=agent_url, agent_name=agent_name)

    def append(self, role: str, content: str) -> None:
        """Record one turn."""
        self.messages.append({"role": role, "content": content})
        self.updated_at = _now()

    @property
    def preview(self) -> str:
        """First user message, one line."""
        for message in self.messages:
            if message.get("role") == "user":
                line = " ".join(message.get("content", "").split())
                return line if len(line) <= 60 else f"{line[:59]}…"
        return "(empty)"

    def to_markdown(self) -> str:
        """Render the transcript."""
        lines = [f"# {self.agent_name} — {self.id}", ""]
        for message in self.messages:
            speaker = "You" if message.get("role") == "user" else self.agent_name
            lines += [f"## {speaker}", "", message.get("content", ""), ""]
        return "\n".join(lines)


def _sessions_dir() -> Path:
    return chat_dir() / "sessions"


def _path(session_id: str) -> Path:
    if not _SESSION_ID.match(session_id):
        msg = f"invalid session id: {session_id!r}"
        raise ValueError(msg)
    return _sessions_dir() / f"{session_id}.json"


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        Path(tmp).replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise


def save(session: ChatSession) -> None:
    """Write *session*; an empty one is not worth a file."""
    if not session.messages:
        return
    _atomic_write(_path(session.id), asdict(session))
    _atomic_write(chat_dir() / "state.json", {"last_session_id": session.id})


def load(session_id: str) -> ChatSession | None:
    """Read one session, or ``None`` when missing or unreadable."""
    try:
        raw = json.loads(_path(session_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        return ChatSession(
            id=str(raw["id"]),
            agent_url=str(raw["agent_url"]),
            agent_name=str(raw.get("agent_name") or raw["agent_url"]),
            created_at=str(raw.get("created_at") or _now()),
            updated_at=str(raw.get("updated_at") or _now()),
            messages=[
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                for m in raw.get("messages") or []
                if isinstance(m, dict)
            ],
        )
    except KeyError:
        return None


def last_session_id() -> str | None:
    """The session saved most recently, if any."""
    try:
        raw = json.loads((chat_dir() / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = raw.get("last_session_id") if isinstance(raw, dict) else None
    return str(value) if value else None


def list_sessions() -> list[ChatSession]:
    """Every saved session, newest first."""
    found = [load(path.stem) for path in _sessions_dir().glob("*.json")]
    sessions = [session for session in found if session is not None]
    return sorted(sessions, key=lambda s: s.updated_at, reverse=True)


def resolve(query: str) -> ChatSession | None:
    """Find a session by full id or unique id prefix."""
    exact = load(query) if _SESSION_ID.match(query) else None
    if exact is not None:
        return exact
    matches = [s for s in list_sessions() if s.id.startswith(query)]
    return matches[0] if len(matches) == 1 else None

"""In-memory LangGraph checkpointer, keyed by the A2A context id."""

from __future__ import annotations

from types import SimpleNamespace

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_STATE = SimpleNamespace(saver=None)


def checkpointer() -> BaseCheckpointSaver:
    """Return the process-scoped checkpointer, creating it on first use."""
    if _STATE.saver is None:
        _STATE.saver = InMemorySaver()
        logger.info("Checkpointer initialised (in-memory; not restart-safe)")
    return _STATE.saver


def reset_checkpointer() -> None:
    """Drop the saver. Intended for tests."""
    _STATE.saver = None

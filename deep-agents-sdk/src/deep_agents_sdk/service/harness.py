"""The agent-harness boundary."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from deep_agents_sdk.models import StreamEvent


@runtime_checkable
class AgentHarness(Protocol):
    """Runs one conversation turn and streams wire events."""

    async def run(self, user_input: str) -> AsyncIterator[StreamEvent]:
        """Stream events for one turn."""
        ...

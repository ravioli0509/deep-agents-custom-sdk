"""The in-process ``run`` command."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from deep_agents_sdk.core import cli
from deep_agents_sdk.models import StreamComplete, TokenUsage

THREADS: list[str | None] = []


class _Agent:
    """Records the thread it was run on and completes at once."""

    def __init__(self, config: object, *, plugin: object) -> None:
        self.last_mutation_attempts: list = []
        self.last_interrupts: list = []

    async def run(self, prompt, *, thread_id=None):
        THREADS.append(thread_id)
        yield StreamComplete(text="done", usage=TokenUsage(), tool_calls=0)


class TestRunTurn:
    @pytest.mark.unit
    async def test_each_turn_gets_its_own_thread(self, monkeypatch):
        # A change-set agent is checkpointed: without a thread LangGraph refuses
        # to run it at all.
        config = SimpleNamespace(mcp=None, cache=SimpleNamespace(url=None, ttl_seconds=600))
        monkeypatch.setattr(cli, "load_env", lambda: None)
        monkeypatch.setattr(cli, "load_config", lambda env: config)
        monkeypatch.setattr(cli.MCPClientRouter, "from_config", staticmethod(lambda mcp: None))
        monkeypatch.setattr(cli, "mcp_router_scope", lambda router: nullcontext())
        monkeypatch.setattr(cli, "CustomDeepAgent", _Agent)
        THREADS.clear()

        assert await cli.run_turn("hi", env=None) == 0
        assert await cli.run_turn("hi", env=None) == 0

        assert len(THREADS) == 2
        assert all(THREADS) and THREADS[0] != THREADS[1]

"""The coordinator's system prompt is identical on every turn.

Anthropic signs the model's ``thinking`` blocks against the system prompt they were
written under and refuses a request whose history carries a block signed under a
different one. A prompt that grew an attachment note on the turn a file arrived did
exactly that: the first file attached mid-conversation failed with a 400.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr
from tool_fixtures import mcp_tool

from deep_agents_sdk.config import AgentConfig, AppConfig, McpConfig, ModelConfig
from deep_agents_sdk.config.mcp import McpServerConfig
from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.mcp.client import MCPClientRouter
from deep_agents_sdk.integrations.mcp.context import mcp_router_scope
from deep_agents_sdk.models.file_processing import (
    ExtractionResult,
    FileAttachment,
    FileKind,
    FileReference,
)
from deep_agents_sdk.service import agent as service


def _file() -> FileAttachment:
    return FileAttachment(
        reference=FileReference(
            file_id="f1", filename="paper.pdf", retrieval_url="https://files.test/f1", index=1
        ),
        kind=FileKind.PDF,
        result=ExtractionResult(content="page one text", content_format="markdown"),
        visual_content=b"%PDF-1.4",
    )


def _config() -> AppConfig:
    return AppConfig(
        name="kei-agent",
        env="local",
        model=ModelConfig(api_key=SecretStr("k"), anthropic_model_id="claude-sonnet-5"),
        mcp=McpConfig(servers=[McpServerConfig(product="inventory", url="http://x/mcp")]),
        agent=AgentConfig(),
    )


async def _turns(monkeypatch: pytest.MonkeyPatch, *turns: dict[str, Any]) -> tuple[list, list]:
    """Run each turn; return the system prompt and the message the graph got, per turn."""
    prompts: list[str] = []
    payloads: list[Any] = []

    async def astream(payload: Any, **_kwargs: Any):
        payloads.append(payload)
        return
        yield

    def build(**kwargs: Any) -> MagicMock:
        prompts.append(kwargs["system_prompt"])
        return MagicMock(astream=astream)

    monkeypatch.setattr(service, "build_agent", build)
    router = MagicMock(spec=MCPClientRouter)
    router.products = ["inventory"]
    router.list_tools = AsyncMock(return_value=McpCatalog(tools=(mcp_tool("getStock"),)))
    agent = service.CustomDeepAgent(_config())
    with mcp_router_scope(router):
        for turn in turns:
            _ = [event async for event in agent.run(**turn)]
    return prompts, payloads


class TestSystemPromptStable:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_file_on_a_later_turn_does_not_change_the_system_prompt(self, monkeypatch):
        prompts, _ = await _turns(
            monkeypatch,
            {"user_input": "hi"},
            {"user_input": "read this", "attachments": [_file()]},
            {"user_input": "and then?"},
        )

        assert len(prompts) == 3
        assert len(set(prompts)) == 1
        assert "paper.pdf" not in prompts[1]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_the_note_reaches_the_model_in_the_message_instead(self, monkeypatch):
        _, payloads = await _turns(
            monkeypatch,
            {"user_input": "hi"},
            {"user_input": "read this", "attachments": [_file()]},
        )

        assert payloads[0]["messages"][0]["content"] == "hi"
        note = payloads[1]["messages"][0]["content"][0]["text"]
        assert note.startswith("<attachments>") and "paper.pdf" in note

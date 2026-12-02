"""A product agent: one Deep Agent turn, projected onto wire events."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import Checkpointer, Command

from deep_agents_sdk.config import AppConfig
from deep_agents_sdk.integrations.deepagents import (
    MutationAttempt,
    UsageLedger,
    build_agent,
    stream_events,
)
from deep_agents_sdk.integrations.deepagents.backend import skill_text
from deep_agents_sdk.integrations.deepagents.checkpointer import (
    checkpointer as shared_checkpointer,
)
from deep_agents_sdk.integrations.deepagents.prompts import prompt_context, render_prompt
from deep_agents_sdk.integrations.mcp import MCPClientError, mcp_router
from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.web import web_tools
from deep_agents_sdk.models import (
    ATTACHMENT_TEXTS_KEY,
    CUD_PLAN_KEY,
    EVIDENCE_KEY,
    RESET_CUD_PLAN,
    RESET_EVIDENCE,
    USER_TURN_KEY,
    StreamError,
    StreamEvent,
)
from deep_agents_sdk.models.file_processing import FileAttachment
from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin
from deep_agents_sdk.service.file_processing import (
    attachment_blocks,
    attachment_texts,
    manifest_text,
)
from deep_agents_sdk.service.tool_filter import (
    filter_catalog,
    mutating_tool_names,
)
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


def _new_turn_update(user_input: str, attachments: list[FileAttachment] | None) -> dict[str, Any]:
    """State overlay for a normal user turn.

    A resume must not use this: the interrupted plan still needs last turn's
    evidence and files. An empty attachment list is an explicit clear, because
    omitting the key would leave the previous files in place.

    The note listing this turn's files is part of the coordinator's message, ahead
    of the files. ``USER_TURN_KEY``, which the mutator reads, holds only the user's
    own message and files.
    """
    blocks = attachment_blocks(attachments or [])
    content: Any = [*blocks, {"type": "text", "text": user_input}] if blocks else user_input
    note = manifest_text(attachments or [])
    if note:
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        shown: Any = [{"type": "text", "text": note}, *parts]
    else:
        shown = content
    return {
        "messages": [{"role": "user", "content": shown}],
        USER_TURN_KEY: content,
        CUD_PLAN_KEY: RESET_CUD_PLAN,
        EVIDENCE_KEY: RESET_EVIDENCE,
        ATTACHMENT_TEXTS_KEY: attachment_texts(attachments or []),
    }


class CustomDeepAgent:
    """Runs one turn of a product agent on the Deep Agents harness."""

    def __init__(
        self,
        config: AppConfig,
        *,
        checkpointer: Checkpointer | None = None,
        plugin: DomainPlugin = DEFAULT_PLUGIN,
    ) -> None:
        """Bind configuration for every turn this instance runs."""
        self._config = config
        self._plugin = plugin
        # ask_user and write approval both resume a paused graph.
        self._checkpointer = checkpointer or shared_checkpointer()
        self._last_mutation_attempts: list[MutationAttempt] = []
        self._last_interrupts: list[Any] = []

    @property
    def last_interrupts(self) -> list[Any]:
        """Interrupts the graph paused on during the last turn."""
        return list(self._last_interrupts)

    @property
    def last_mutation_attempts(self) -> list[MutationAttempt]:
        """Mutating tool calls the tripwire refused during the last turn."""
        return list(self._last_mutation_attempts)

    def _prompt_context(self) -> dict[str, str]:
        """Variables the prompts may use, for this turn's products."""
        return prompt_context(self._config.name, self._products(), web=self._config.web.fetch)

    def _system_prompt(self) -> str:
        """Render the coordinator's system prompt.

        It is the same on every turn. The model's ``thinking`` blocks stay in the
        thread, signed against the system prompt they were written under, and
        Anthropic rejects the next request if that prompt has changed. Whatever
        differs from turn to turn, such as the attachment note, goes in the user's
        message instead.
        """
        prompt = render_prompt(
            self._config.agent.system_prompt, **self._prompt_context()
        ).system_prompt
        skills = skill_text(*self._config.agent.coordinator_skills)
        return f"{prompt}\n\n{skills}" if skills else prompt

    def _products(self) -> list[str]:
        """Products this turn may use: configured names that have an MCP server."""
        reachable = mcp_router().products
        requested = self._config.agent.products
        if not requested:
            return list(reachable)
        allowed = [name for name in requested if name in set(reachable)]
        if not allowed:
            logger.warning(
                "No configured product has an MCP server: configured=%s servers=%s",
                list(requested),
                list(reachable),
            )
        return allowed

    async def _catalog(self) -> McpCatalog:
        """Fetch and filter the tool catalog for this turn."""
        return filter_catalog(await mcp_router().list_tools(), self._products())

    async def run(
        self,
        user_input: str,
        *,
        thread_id: str | None = None,
        resume: Command | None = None,
        attachments: list[FileAttachment] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream events for one turn."""
        usage = UsageLedger()
        attempts: list[MutationAttempt] = []
        self._last_mutation_attempts = attempts
        self._last_interrupts = []

        try:
            catalog = await self._catalog()
        except MCPClientError as exc:
            logger.error("Tool catalog unavailable: %s", exc.message)
            yield StreamError(
                message=exc.message,
                usage=usage.usage,
                error_codes=("MCP_CATALOG_UNAVAILABLE",),
            )
            return

        tools = [*catalog.tools, *web_tools(self._config.web)]
        if not tools:
            yield StreamError(
                message="No MCP tools are available for this caller.",
                usage=usage.usage,
                error_codes=("MCP_NO_ENTITLED_TOOLS",),
            )
            return

        agent = build_agent(
            tools=tools,
            mutating=mutating_tool_names(
                tools, unknown_tools=self._config.agent.safety.unknown_tools
            ),
            model_config=self._config.model,
            agent_config=self._config.agent,
            subagent_config=self._config.subagents,
            system_prompt=self._system_prompt(),
            usage=usage,
            mutation_attempts=attempts,
            checkpointer=self._checkpointer,
            plugin=self._plugin,
            name=self._config.name,
            prompt_context=self._prompt_context(),
        )

        config: RunnableConfig = {"configurable": {"thread_id": thread_id}} if thread_id else {}
        payload: Any = resume
        if resume is None:
            payload = _new_turn_update(user_input, attachments)
        stream = agent.astream(
            payload,
            config=config,
            stream_mode=["messages", "updates", "custom"],
            subgraphs=True,
        )
        async for event in stream_events(
            stream,
            tools=tools,
            usage=usage,
            progress=self._plugin.labels,
        ):
            yield event

        if thread_id and self._checkpointer is not None:
            snapshot = await agent.aget_state(config)
            self._last_interrupts = list(snapshot.interrupts or [])
            if self._last_interrupts:
                logger.info("Turn paused on %d interrupt(s)", len(self._last_interrupts))

"""Assemble the Deep Agent for one turn."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import _get_default_model_profile
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer

from deep_agents_sdk.config import AgentConfig, ModelConfig, SubagentConfig
from deep_agents_sdk.integrations.deepagents.ask_user import ask_user_tool
from deep_agents_sdk.integrations.deepagents.change_set import (
    SUBMIT_CHANGE_SET_TOOL,
    change_set_tool,
)
from deep_agents_sdk.integrations.deepagents.middleware import (
    ChangeSetValidationMiddleware,
    MutationAttempt,
    MutationTripwireMiddleware,
    PlanBoundGuard,
    ToolSurfaceMiddleware,
    UsageLedger,
    UsageMiddleware,
)
from deep_agents_sdk.integrations.deepagents.subagents import TASK_TOOL, build_subagents
from deep_agents_sdk.integrations.mcp.tools import tool_catalog_text
from deep_agents_sdk.models import CustomDeepAgentState
from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

MAX_DELEGATIONS_PER_TURN = 2

_FALLBACK_PROFILE_MODEL = "claude-sonnet-5"


def build_model(config: ModelConfig) -> BaseChatModel:
    """Construct the Anthropic chat model."""
    kwargs: dict[str, object] = {
        "model_name": config.anthropic_model_id,
        "api_key": config.api_key,
        "profile": _get_default_model_profile(config.anthropic_model_id)
        or _get_default_model_profile(_FALLBACK_PROFILE_MODEL),
        "max_tokens_to_sample": config.max_tokens,
        "timeout": float(config.read_timeout_seconds),
        "max_retries": 2,
        "stop": None,
    }
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.effort is not None:
        kwargs["reasoning_effort"] = config.effort
    return ChatAnthropic(**kwargs)  # type: ignore[arg-type]  # kwargs is heterogeneous by construction


def visible_tool_names(tools: list[BaseTool], *, has_subagents: bool) -> frozenset[str]:
    """Return the tool names the coordinator's model may see."""
    names = frozenset(tool.name for tool in tools)
    if has_subagents:
        names |= {TASK_TOOL}
    return names


def build_agent(
    *,
    tools: Sequence[BaseTool],
    mutating: frozenset[str],
    model_config: ModelConfig,
    agent_config: AgentConfig,
    subagent_config: SubagentConfig,
    system_prompt: str,
    usage: UsageLedger,
    mutation_attempts: list[MutationAttempt],
    checkpointer: Checkpointer | None = None,
    plugin: DomainPlugin = DEFAULT_PLUGIN,
    name: str = "agent",
    prompt_context: Mapping[str, str] | None = None,
) -> CompiledStateGraph:
    """Build the compiled Deep Agent for one turn."""
    reads = [tool for tool in tools if tool.name not in mutating]
    writes = [tool for tool in tools if tool.name in mutating]
    handlers = plugin.draft_handlers(reads)
    ask = ask_user_tool()
    change_set_writes = bool(writes)
    if agent_config.mutations == "change_set" and change_set_writes:
        coordinator_tools: list[BaseTool] = [
            change_set_tool(
                writes,
                handlers,
                plan=subagent_config.mutator,
                policy=agent_config.safety,
                labels=plugin.labels,
            ),
            ask,
        ]
    else:
        coordinator_tools = [ask, *writes]
    investigator_model = None
    if subagent_config.investigator_effort is not None:
        investigator_model = build_model(
            model_config.model_copy(update={"effort": subagent_config.investigator_effort})
        )
    subagents = build_subagents(
        config=subagent_config,
        read_tools=reads,
        tool_catalog=tool_catalog_text(writes),
        investigator_model=investigator_model,
        investigator_skills=agent_config.investigator_skills,
        plan_model=plugin.plan_model,
        projections=plugin.projections,
        prompt_context=prompt_context,
    )
    allowed_names = visible_tool_names(coordinator_tools, has_subagents=bool(subagents))

    middleware: list[Any] = [
        UsageMiddleware(usage),
        ModelCallLimitMiddleware(thread_limit=agent_config.max_model_calls),
        ToolCallLimitMiddleware(thread_limit=agent_config.max_tool_calls),
        ToolCallLimitMiddleware(
            tool_name=TASK_TOOL,
            # The visualizer is a third delegate, after the investigator and mutator.
            run_limit=MAX_DELEGATIONS_PER_TURN + int(subagent_config.visualizer),
            exit_behavior="continue",
        ),
    ]
    # The pause is before the tool runs, so the approved arguments are what run.
    interrupt_on: dict[str, bool] | None = None
    if agent_config.mutations == "approve":
        interrupt_on = {name: True for name in sorted(mutating)}
    elif agent_config.mutations == "change_set" and change_set_writes:
        interrupt_on = {SUBMIT_CHANGE_SET_TOOL: True}

    if agent_config.requires_approval_gate and writes:
        if not interrupt_on:
            msg = (
                f"mutations={agent_config.mutations!r} requires an approval gate "
                f"but no interrupt_on was configured for {len(writes)} write tools"
            )
            raise RuntimeError(msg)
        if checkpointer is None:
            msg = (
                f"mutations={agent_config.mutations!r} requires a checkpointer: "
                "an approval spans two turns and cannot resume without one"
            )
            raise RuntimeError(msg)
    if agent_config.mutations == "tripwire":
        middleware.append(MutationTripwireMiddleware(mutating=mutating, attempts=mutation_attempts))
    if agent_config.mutations == "change_set" and change_set_writes:
        middleware.append(PlanBoundGuard(writes=mutating))
        middleware.append(
            ChangeSetValidationMiddleware(
                tools=writes,
                handlers=handlers,
                policy=agent_config.safety,
            )
        )
    middleware.extend(plugin.projections())
    middleware.append(ToolSurfaceMiddleware(keep=allowed_names))

    agent = create_deep_agent(
        model=build_model(model_config),
        tools=coordinator_tools,
        system_prompt=system_prompt,
        middleware=[
            FilesystemMiddleware(backend=StateBackend(), tools=["read_file"]),
            *middleware,
        ],  # type: ignore[arg-type]
        subagents=subagents or None,
        interrupt_on=interrupt_on,  # type: ignore[arg-type]
        state_schema=CustomDeepAgentState,
        backend=StateBackend(),
        checkpointer=checkpointer,
        name=name,
    )
    logger.info(
        "Deep Agent built: plugin=%s tools=%d mutating=%d mode=%s subagents=%s",
        plugin.name,
        len(tools),
        len(mutating),
        agent_config.mutations,
        [spec["name"] for spec in subagents] or "none",
    )
    return agent

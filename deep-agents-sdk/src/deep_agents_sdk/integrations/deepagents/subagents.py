"""Subagent specs for the coordinator's ``task`` tool."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any

from deepagents.backends import StateBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.subagents import SubAgent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from deep_agents_sdk.config import SubagentConfig
from deep_agents_sdk.integrations.deepagents.attachments import AttachmentInjectionMiddleware
from deep_agents_sdk.integrations.deepagents.backend import skill_text
from deep_agents_sdk.integrations.deepagents.charts import ChartCaptureMiddleware
from deep_agents_sdk.integrations.deepagents.cud_plan import (
    PlanCaptureMiddleware,
    UserTurnInjectionMiddleware,
)
from deep_agents_sdk.integrations.deepagents.evidence import (
    EvidenceCaptureMiddleware,
    EvidenceInjectionMiddleware,
)
from deep_agents_sdk.integrations.deepagents.middleware import ToolSurfaceMiddleware
from deep_agents_sdk.integrations.deepagents.prompts import render_prompt
from deep_agents_sdk.models import ChartSpec, CudPlan, InvestigationEvidence
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

INVESTIGATOR = "investigator"
MUTATOR = "mutator"
VISUALIZER = "visualizer"

TASK_TOOL = "task"
# Above this, deepagents files the result and tells the model to read_file it.
SUBAGENT_EVICTION_TOKENS = 100_000
INVESTIGATOR_MODEL_CALLS = 8
INVESTIGATOR_TOOL_CALLS = 6
# The mutator has no tools: one structured reply, plus room for one retry.
MUTATOR_MODEL_CALLS = 2
# The visualizer has no tools either: one structured reply, plus one retry.
VISUALIZER_MODEL_CALLS = 2


def _subagent_middleware(
    allowed: frozenset[str], projections: Sequence[AgentMiddleware]
) -> list[Any]:
    """Build the middleware every subagent stack needs."""
    return [
        FilesystemMiddleware(
            backend=StateBackend(),
            tools=["read_file"],
            tool_token_limit_before_evict=SUBAGENT_EVICTION_TOKENS,
        ),
        *projections,
        ToolSurfaceMiddleware(keep=allowed),
    ]


def build_subagents(
    *,
    config: SubagentConfig,
    read_tools: Sequence[BaseTool],
    tool_catalog: str,
    investigator_model: BaseChatModel | None = None,
    investigator_skills: tuple[str, ...] = (),
    plan_model: type[BaseModel] = CudPlan,
    projections: Callable[[], Sequence[AgentMiddleware]] = list,
    prompt_context: Mapping[str, str] | None = None,
) -> list[SubAgent]:
    """Build the enabled subagent specs."""
    context = dict(prompt_context or {})
    specs: list[SubAgent] = []

    if config.investigator:
        prompt = render_prompt(INVESTIGATOR, **context)
        investigator = SubAgent(
            name=INVESTIGATOR,
            description=prompt.description,
            system_prompt=(
                f"{prompt.system_prompt}\n\n"
                f"Today's date is {date.today().isoformat()}.\n\n"
                f"{skill_text(*investigator_skills)}"
            ),
            tools=read_tools,
            middleware=[
                ModelCallLimitMiddleware(run_limit=INVESTIGATOR_MODEL_CALLS, exit_behavior="end"),
                # "end" returns nothing. "continue" still lets it write what it found.
                ToolCallLimitMiddleware(
                    run_limit=INVESTIGATOR_TOOL_CALLS, exit_behavior="continue"
                ),
                *_subagent_middleware(frozenset(tool.name for tool in read_tools), projections()),
                AttachmentInjectionMiddleware(),
                # Copies findings into state. structured_response is not written back.
                EvidenceCaptureMiddleware(),
            ],  # type: ignore[arg-type]
            response_format=InvestigationEvidence,
        )
        if investigator_model is not None:
            investigator["model"] = investigator_model
        specs.append(investigator)

    if config.mutator:
        prompt = render_prompt(MUTATOR, **context, tool_catalog=tool_catalog)
        specs.append(
            SubAgent(
                name=MUTATOR,
                description=prompt.description,
                system_prompt=prompt.system_prompt,
                tools=[],
                middleware=[
                    ModelCallLimitMiddleware(run_limit=MUTATOR_MODEL_CALLS, exit_behavior="end"),
                    *_subagent_middleware(frozenset(), projections()),
                    # The mutator reads the user message from state.
                    UserTurnInjectionMiddleware(),
                    EvidenceInjectionMiddleware(),
                    # Puts the plan in state for submit_change_set.
                    PlanCaptureMiddleware(),
                ],  # type: ignore[arg-type]
                response_format=plan_model,
            )
        )

    if config.visualizer:
        prompt = render_prompt(VISUALIZER, **context)
        specs.append(
            SubAgent(
                name=VISUALIZER,
                description=prompt.description,
                system_prompt=prompt.system_prompt,
                tools=[],
                middleware=[
                    ModelCallLimitMiddleware(run_limit=VISUALIZER_MODEL_CALLS, exit_behavior="end"),
                    *_subagent_middleware(frozenset(), projections()),
                    UserTurnInjectionMiddleware(),
                    AttachmentInjectionMiddleware(),
                    EvidenceInjectionMiddleware(),
                    ChartCaptureMiddleware(),
                ],  # type: ignore[arg-type]
                response_format=ChartSpec,
            )
        )

    logger.info("Subagents enabled: %s", [spec["name"] for spec in specs] or "none")
    return specs

"""Agent harness settings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from deep_agents_sdk.models import SafetyPolicy

MutationMode = Literal["tripwire", "approve", "change_set", "allow"]

GATED_MUTATION_MODES: frozenset[str] = frozenset({"approve", "change_set"})


class AgentConfig(BaseModel):
    """Harness behaviour knobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system_prompt: str = Field(
        default="coordinator",
        min_length=1,
        description="Prompt file stem under ``config/prompts`` (without ``.md``).",
    )
    products: tuple[str, ...] = Field(
        default=(),
        description=(
            "MCP products this agent may use. Empty means every server listed "
            "in ``mcp.servers``. A name with no matching server is ignored."
        ),
    )
    coordinator_skills: tuple[str, ...] = Field(
        default=(),
        description="Skill directories under ``<AGENT_HOME>/skills`` inlined into the coordinator.",
    )
    investigator_skills: tuple[str, ...] = Field(
        default=(),
        description="Skill directories inlined into the investigator.",
    )
    max_model_calls: int = Field(default=25, gt=0, description="Model-call budget per turn.")
    max_tool_calls: int = Field(default=40, gt=0, description="Tool-call budget per turn.")
    mutations: MutationMode = Field(
        default="tripwire", description="How mutating tool calls are handled."
    )
    safety: SafetyPolicy = Field(
        default_factory=SafetyPolicy,
        description="Runtime write rules: unknown-tool classification and plan budgets.",
    )

    @property
    def requires_approval_gate(self) -> bool:
        """Whether this mode must pause for approval before any write."""
        return self.mutations in GATED_MUTATION_MODES

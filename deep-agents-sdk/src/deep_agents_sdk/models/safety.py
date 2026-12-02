"""Runtime safety rules the model cannot talk its way around."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

UnknownToolMode = Literal["read", "write"]


class PlanBudget(BaseModel):
    """Caps on one change set, counted in code before and after approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_changes: int | None = Field(default=None, ge=0)
    max_creates: int | None = Field(default=None, ge=0)
    max_updates: int | None = Field(default=None, ge=0)
    max_deletes: int | None = Field(default=None, ge=0)


class SafetyPolicy(BaseModel):
    """What this harness enforces that Deep Agents and Claude Agent SDK do not."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unknown_tools: UnknownToolMode = Field(
        default="write",
        description=(
            "How a third-party MCP tool with no readOnlyHint is classified. "
            "write is fail-closed: it must go through the change set."
        ),
    )
    budgets: PlanBudget = Field(default_factory=PlanBudget)
    freshness: bool = Field(
        default=True,
        description=(
            "Re-read records a write assumed, after approval and immediately "
            "before it runs. A drift withholds that write and the rest of the plan."
        ),
    )

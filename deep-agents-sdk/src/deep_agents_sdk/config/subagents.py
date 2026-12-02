"""Which subagents the coordinator may delegate to."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class SubagentConfig(BaseModel):
    """Per-subagent enable flags."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    investigator: bool = Field(
        default=True,
        description="Read-only evidence gathering in an isolated context.",
    )
    mutator: bool = Field(
        default=True,
        # "drafter" was briefly its name; configs written for it still load.
        validation_alias=AliasChoices("mutator", "drafter"),
        description=(
            "Plans the CUD change set (creates, updates, bulk actions) that "
            "submit_change_set takes by reference. No tools."
        ),
    )
    visualizer: bool = Field(
        default=False,
        description=(
            "Turns evidence or attached data into a chart spec the client draws. "
            "No tools, so it cannot read or write anything itself. Off by default."
        ),
    )
    investigator_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default="low",
        description=(
            "Reasoning effort for the investigator. Its work is lookups, and "
            "at the default (high) it spent up to 1.5k hidden tokens choosing "
            "a single read. None inherits the coordinator's model."
        ),
    )

    @property
    def any_enabled(self) -> bool:
        """Whether any subagent is enabled."""
        return self.investigator or self.mutator or self.visualizer

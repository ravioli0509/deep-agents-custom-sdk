"""Wire events emitted by an agent harness for one turn."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from deep_agents_sdk.models.chart import ChartSpec


class TokenUsage(BaseModel):
    """Token counts accumulated over one turn."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0, description="Model invocations this turn.")

    def merged(self, other: TokenUsage) -> TokenUsage:
        """Return the element-wise sum of this usage and *other*."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens
            + other.cache_creation_input_tokens,
            model_calls=self.model_calls + other.model_calls,
        )


STEP_KIND = "step"
"""``kind`` of the data part that carries one :class:`StreamThought` to a client."""

type StepKind = Literal["subagent", "tool", "approval", "question", "note"]


class StreamThought(BaseModel):
    """Progress signal for one step of the turn: a tool call, a subagent, or a note."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["thought"] = "thought"
    tool_name: str = Field(..., min_length=1)
    display_name: str | None = None
    status: Literal["started", "succeeded", "failed", "refused"] = "started"
    detail: str | None = None
    call_id: str | None = Field(
        default=None, description="Ties a step's start to its end. None for a note."
    )
    step: StepKind = Field(default="tool", description="What kind of step this is.")
    agent: str | None = Field(
        default=None,
        description="Which agent ran the step: a subagent's name, or None for the coordinator.",
    )
    subagent: str | None = Field(
        default=None, description="For a ``subagent`` step, the subagent it hands work to."
    )

    def to_part_data(self) -> dict[str, object]:
        """The step for a client. Carries the label, never the raw tool name."""
        return {
            "kind": STEP_KIND,
            "call_id": self.call_id or "",
            "label": self.display_name or "",
            "status": self.status,
            "step": self.step,
            "agent": self.agent or "",
            "subagent": self.subagent or "",
            "detail": (self.detail or "")[:300],
        }


class StreamChunk(BaseModel):
    """A fragment of the agent's answer text."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["chunk"] = "chunk"
    text: str


class StreamChart(BaseModel):
    """A chart the visualizer produced, for the client to draw."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["chart"] = "chart"
    chart: ChartSpec


class StreamComplete(BaseModel):
    """Terminal success event."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["complete"] = "complete"
    text: str = Field(default="", description="Final answer text.")
    usage: TokenUsage = Field(default_factory=TokenUsage)
    tool_calls: int = Field(default=0, ge=0)


class StreamError(BaseModel):
    """Terminal failure event."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["error"] = "error"
    message: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error_codes: tuple[str, ...] = ()


type StreamEvent = StreamThought | StreamChunk | StreamChart | StreamComplete | StreamError

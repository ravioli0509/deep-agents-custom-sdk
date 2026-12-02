"""Chat model settings for the Anthropic API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class ModelConfig(BaseModel):
    """Inference settings for the agent's chat model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    api_key: SecretStr = Field(description="Anthropic workspace key.")
    anthropic_model_id: str = Field(min_length=1, description="Anthropic model name.")
    read_timeout_seconds: int = Field(
        default=300,
        gt=0,
        description="Request timeout. A long change-set turn outlasts a short default.",
    )
    max_tokens: int = Field(default=8192, gt=0, description="Response token ceiling.")
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Sampling temperature, omitted from the request when unset. "
            "Newer models reject the parameter outright rather than ignoring "
            "it, so it cannot be sent unconditionally."
        ),
    )
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description=(
            "Reasoning effort for the coordinator, sent as output_config.effort. "
            "Unset leaves the API default (high). Thinking is on by default on "
            "Sonnet 5 and its tokens dominate turn latency."
        ),
    )

"""Cache settings: re-fetchable data only, never user records, credentials, or checkpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CacheConfig(BaseModel):
    """Valkey when ``url`` is set; in-memory otherwise."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str | None = Field(default=None, description="Valkey/Redis URL. None runs in-memory.")
    ttl_seconds: int = Field(default=600, gt=0, description="How long a cached entry lives.")

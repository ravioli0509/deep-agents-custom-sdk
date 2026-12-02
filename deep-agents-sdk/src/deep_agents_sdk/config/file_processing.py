"""Settings for fetching and extracting inbound attachments."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FileProcessingSettings(BaseModel):
    """Limits and allowlists for attachment handling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="Process inbound attachments.")
    allowed_hosts: tuple[str, ...] = Field(
        default=(),
        description="Exact hostnames permitted as retrieval origins. Empty rejects every URL.",
    )
    require_https: bool = Field(
        default=True, description="Reject plain http retrieval URLs. Local dev only when false."
    )
    allow_loopback: bool = Field(
        default=False, description="Permit localhost retrieval URLs. Local dev only."
    )
    max_files: int = Field(default=20, ge=1, description="Attachments accepted per turn.")
    max_file_bytes: int = Field(
        default=32 * 1024 * 1024, ge=1, description="Largest attachment accepted."
    )
    max_chars_per_file: int = Field(
        default=200_000, ge=1_000, description="Extracted text kept per attachment."
    )
    fetch_timeout_seconds: float = Field(
        default=30.0, gt=0, description="Per-file download timeout."
    )
    vision_max_pages: int = Field(
        default=20, ge=1, description="PDF pages sent to the vision model."
    )

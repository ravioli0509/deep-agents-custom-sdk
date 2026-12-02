"""Consent requests and responses on the A2A wire."""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

CONSENT_REQUEST_KIND = "consent-request"
CONSENT_RESPONSE_KIND = "consent-response"


class ConsentRequest(BaseModel):
    """One mutating call awaiting approval."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    request_id: str = Field(
        validation_alias=AliasChoices("request_id", "request-id"),
        serialization_alias="request-id",
    )
    tool_name: str = Field(
        validation_alias=AliasChoices("tool_name", "tool-name"),
        serialization_alias="tool-name",
    )
    description: str = Field(default="")
    parameters: str = Field(
        default="",
        description="Resolved arguments as JSON, shown verbatim to the user.",
    )
    category: str = Field(default="", description="Grouping label for the panel.")

    def to_part_data(self) -> dict[str, Any]:
        """Render as an A2A DataPart payload."""
        return {
            "kind": CONSENT_REQUEST_KIND,
            "data": self.model_dump(by_alias=True),
        }


class ConsentResponse(BaseModel):
    """The user's decision on one request."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    request_id: str = Field(
        validation_alias=AliasChoices("request_id", "request-id"),
        serialization_alias="request-id",
    )
    tool_name: str = Field(
        default="",
        validation_alias=AliasChoices("tool_name", "tool-name"),
        serialization_alias="tool-name",
    )
    granted: bool = Field(
        validation_alias=AliasChoices("granted", "grant-status"),
        serialization_alias="grant-status",
    )

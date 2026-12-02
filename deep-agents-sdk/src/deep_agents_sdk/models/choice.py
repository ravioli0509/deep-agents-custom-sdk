"""Choice requests and responses on the A2A wire."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

CHOICE_REQUEST_KIND = "choice-request"
CHOICE_RESPONSE_KIND = "choice-response"
CHOICE_INTERRUPT_KIND = "choice"


class ChoiceOption(BaseModel):
    """One item in a pick-list shown to the user."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: Annotated[str, Field(min_length=1, description="Stable id the client sends back.")]
    label: Annotated[str, Field(min_length=1, description="Text shown on the option.")]
    description: Annotated[str, Field(description="Optional extra line under the label.")] = ""


class ChoiceRequest(BaseModel):
    """One question awaiting a pick from a short list."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    request_id: str = Field(
        validation_alias=AliasChoices("request_id", "request-id"),
        serialization_alias="request-id",
    )
    question: Annotated[str, Field(min_length=1, description="What the user must decide.")]
    options: Annotated[
        list[ChoiceOption], Field(min_length=2, description="Distinct labels to pick from.")
    ]
    allow_multiple: bool = Field(
        default=False,
        validation_alias=AliasChoices("allow_multiple", "allow-multiple"),
        serialization_alias="allow-multiple",
        description="Whether more than one option may be chosen.",
    )

    def to_part_data(self) -> dict[str, Any]:
        """Render as an A2A DataPart payload."""
        return {
            "kind": CHOICE_REQUEST_KIND,
            "data": self.model_dump(by_alias=True),
        }


class ChoiceResponse(BaseModel):
    """The user's pick on one request."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    request_id: str = Field(
        validation_alias=AliasChoices("request_id", "request-id"),
        serialization_alias="request-id",
    )
    selected: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("selected", "option-ids"),
        serialization_alias="option-ids",
        description="Chosen option ids, in the order the user picked them.",
    )

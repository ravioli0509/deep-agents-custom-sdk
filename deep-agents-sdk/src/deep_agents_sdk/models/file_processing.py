"""Inbound attachments and their extracted content."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

ATTACHMENT_KIND = "file"


class FileKind(StrEnum):
    """Detected category used to route extraction."""

    SPREADSHEET = "spreadsheet"
    PDF = "pdf"
    IMAGE = "image"
    MARKDOWN = "markdown"
    TEXT_DOCUMENT = "text_document"
    UNKNOWN = "unknown"


class ExtractionErrorCode(StrEnum):
    """Why an attachment could not be turned into readable text."""

    FETCH_FAILED = "FETCH_FAILED"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_FILE_TYPE = "UNSUPPORTED_FILE_TYPE"
    PASSWORD_REQUIRED = "PASSWORD_REQUIRED"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"


class FileReference(BaseModel):
    """An inbound attachment, before anything has been fetched."""

    model_config = ConfigDict(extra="forbid")

    file_id: str = Field(..., min_length=1, description="Stable file identifier.")
    filename: str = Field(..., min_length=1, description="Original filename.")
    mime_type: str | None = Field(default=None, description="Declared media type.")
    retrieval_url: str = Field(
        default="", description="Signed download URL. Empty when the bytes came inline."
    )
    inline_content: bytes | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Bytes sent inside the message (an A2A raw part). Never persisted.",
    )
    index: int = Field(..., ge=1, description="1-based position among this turn's files.")
    short_summary: str = Field(default="", description="Platform-supplied label, if any.")

    @model_validator(mode="after")
    def _has_a_source(self) -> FileReference:
        """Require a URL to fetch or bytes already in hand."""
        if not self.retrieval_url and self.inline_content is None:
            msg = "a file reference needs a retrieval_url or inline_content"
            raise ValueError(msg)
        return self


class FetchedFile(BaseModel):
    """Raw bytes for one attachment. Never persisted."""

    model_config = ConfigDict(extra="forbid")

    reference: FileReference
    content: bytes = Field(..., description="Raw file bytes.")


class ExtractionResult(BaseModel):
    """What an extractor produced for one attachment."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(default="", description="Extracted text.")
    content_format: str = Field(default="text", description="``text`` or ``markdown``.")
    extraction_method: str = Field(default="", description="Which extractor ran.")
    truncated: bool = Field(default=False, description="Whether content was cut.")
    success: bool = Field(default=True, description="Whether extraction succeeded.")
    error: str = Field(default="", description="Operator-facing failure detail.")
    error_code: ExtractionErrorCode | None = Field(
        default=None, description="Closed failure taxonomy."
    )


class FileAttachment(BaseModel):
    """One attachment, its detected kind, and its extraction outcome."""

    model_config = ConfigDict(extra="forbid")

    reference: FileReference
    kind: FileKind = Field(default=FileKind.UNKNOWN)
    result: ExtractionResult = Field(default_factory=ExtractionResult)
    visual_content: bytes | None = Field(
        default=None,
        description=(
            "Page-clamped bytes for a PDF or image, attached to the user "
            "message so the model sees the document rather than only its "
            "transcription. None for kinds with nothing to look at."
        ),
    )


class AttachmentText(BaseModel):
    """Extracted text of one attachment, shared with subagents as state."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., ge=1, description="1-based position among the turn's files.")
    filename: str = Field(..., min_length=1, description="Original filename.")
    text: str = Field(default="", description="Extracted text, as the coordinator saw it.")
    truncated: bool = Field(default=False, description="Whether extraction cut the text.")

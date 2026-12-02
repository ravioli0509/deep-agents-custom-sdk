"""Plain-text and markdown attachments."""

from __future__ import annotations

from deep_agents_sdk.models.file_processing import ExtractionResult, FetchedFile, FileKind


def extract_text(file: FetchedFile, kind: FileKind, *, max_chars: int) -> ExtractionResult:
    """Decode a text attachment."""
    text = file.content.decode("utf-8", errors="replace")
    truncated = len(text) > max_chars
    return ExtractionResult(
        content=text[:max_chars],
        content_format="markdown" if kind is FileKind.MARKDOWN else "text",
        extraction_method="decode-utf8",
        truncated=truncated,
    )

"""Parse attachment parts off an inbound A2A message.

A malformed attachment fails the turn. Two shapes are accepted:

- A ``kind == "file"`` DataPart, fetched from a URL. ``filename`` and
  ``media_type`` sit on the part; ``id`` and ``url`` sit in the inner ``data``
  object.
- A raw part: the file's bytes inside the message, with ``filename`` on the
  part. Nothing is fetched. This is how the chat REPL sends a dropped file.
"""

from __future__ import annotations

import mimetypes
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

from a2a.types import Part
from google.protobuf.json_format import MessageToDict

from deep_agents_sdk.config.file_processing import FileProcessingSettings
from deep_agents_sdk.integrations.file.fetcher import is_allowed_url
from deep_agents_sdk.models.file_processing import ATTACHMENT_KIND, FileReference
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


class MalformedFilePartReason(StrEnum):
    """Why one inbound attachment part was rejected at parse time."""

    INVALID_ATTACHMENT = "invalid_attachment"
    MISSING_FILENAME = "missing_filename"
    MISSING_MEDIA_TYPE = "missing_media_type"
    MISSING_URL = "missing_url"
    INVALID_URL = "invalid_url"


@dataclass(frozen=True, slots=True)
class MalformedFilePart:
    """One rejected attachment, addressed by its 1-based file index."""

    index: int
    reason: MalformedFilePartReason
    filename: str | None = None
    rejected_origin: str | None = None


class FileParseError(Exception):
    """Raised when one or more inbound attachment parts cannot be parsed."""

    def __init__(self, parts: Sequence[MalformedFilePart]) -> None:
        """Record every rejected part."""
        self.parts = tuple(parts)
        detail = ", ".join(
            f"file {part.index} ({part.filename or 'unnamed'}): {part.reason}"
            for part in self.parts
        )
        super().__init__(f"inbound attachments could not be parsed — {detail}")
        self.message = str(self)


def _non_empty(value: object) -> str | None:
    """Return *value* as a non-empty string, or ``None``."""
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    return trimmed or None


def _data_dict(part: Part) -> dict[str, Any] | None:
    """Return a DataPart's payload as a plain mapping."""
    if not part.HasField("data"):
        return None
    decoded = MessageToDict(part.data)
    return decoded if isinstance(decoded, dict) else None


def _guess_media_type(filename: str) -> str:
    """Guess a media type from *filename*; detection reads the bytes anyway."""
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def _origin(url: str) -> str:
    """Return a URL's scheme and host, for logging a rejection."""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.hostname}" if parsed.hostname else "?"


def parse_file_references(
    parts: Sequence[Part], settings: FileProcessingSettings
) -> list[FileReference]:
    """Map inbound attachment parts into file references."""
    references: list[FileReference] = []
    malformed: list[MalformedFilePart] = []
    index = 0

    for part in parts:
        if part.HasField("raw"):
            index += 1
            filename = _non_empty(part.filename)
            if filename is None:
                malformed.append(
                    MalformedFilePart(index=index, reason=MalformedFilePartReason.MISSING_FILENAME)
                )
                continue
            references.append(
                FileReference(
                    file_id=f"inline-{index}",
                    filename=filename,
                    mime_type=_non_empty(part.media_type) or _guess_media_type(filename),
                    inline_content=bytes(part.raw),
                    index=index,
                )
            )
            continue

        payload = _data_dict(part)
        if payload is None or payload.get("kind") != ATTACHMENT_KIND:
            continue
        index += 1

        # id and url are inside the attachment's own data object.
        inner = payload.get("data")
        inner = inner if isinstance(inner, dict) else {}
        file_id = _non_empty(inner.get("id"))
        filename = _non_empty(part.filename)
        media_type = _non_empty(part.media_type)
        url = _non_empty(inner.get("url"))

        if file_id is None:
            malformed.append(
                MalformedFilePart(index=index, reason=MalformedFilePartReason.INVALID_ATTACHMENT)
            )
            continue
        if filename is None:
            malformed.append(
                MalformedFilePart(index=index, reason=MalformedFilePartReason.MISSING_FILENAME)
            )
            continue
        if media_type is None:
            malformed.append(
                MalformedFilePart(
                    index=index,
                    reason=MalformedFilePartReason.MISSING_MEDIA_TYPE,
                    filename=filename,
                )
            )
            continue
        if url is None:
            malformed.append(
                MalformedFilePart(
                    index=index,
                    reason=MalformedFilePartReason.MISSING_URL,
                    filename=filename,
                )
            )
            continue
        if not is_allowed_url(url, settings):
            malformed.append(
                MalformedFilePart(
                    index=index,
                    reason=MalformedFilePartReason.INVALID_URL,
                    filename=filename,
                    rejected_origin=_origin(url),
                )
            )
            continue

        references.append(
            FileReference(
                file_id=file_id,
                filename=filename,
                mime_type=media_type,
                retrieval_url=url,
                index=index,
                short_summary=_non_empty(inner.get("short-summary")) or "",
            )
        )

    if malformed:
        for part_error in malformed:
            logger.warning(
                "Rejected attachment %d (%s): %s%s",
                part_error.index,
                part_error.filename or "unnamed",
                part_error.reason,
                f" origin={part_error.rejected_origin}" if part_error.rejected_origin else "",
            )
        raise FileParseError(malformed)
    return references

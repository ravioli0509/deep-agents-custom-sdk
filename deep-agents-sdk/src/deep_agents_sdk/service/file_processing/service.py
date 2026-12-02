"""Turn inbound attachments into readable text."""

from __future__ import annotations

import asyncio

import pypdf.errors
from langchain_core.language_models import BaseChatModel

from deep_agents_sdk.config.file_processing import FileProcessingSettings
from deep_agents_sdk.integrations.file.fetcher import FileFetcher, FileFetchError
from deep_agents_sdk.models.file_processing import (
    ExtractionErrorCode,
    ExtractionResult,
    FetchedFile,
    FileAttachment,
    FileKind,
    FileReference,
)
from deep_agents_sdk.service.file_processing.detect import detect_kind
from deep_agents_sdk.service.file_processing.extractors import (
    extract_spreadsheet,
    extract_text,
)
from deep_agents_sdk.service.file_processing.extractors.vision import clamp_pdf_pages, pdf_text
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_TEXT_KINDS = frozenset({FileKind.MARKDOWN, FileKind.TEXT_DOCUMENT})
_VISION_KINDS = frozenset({FileKind.PDF, FileKind.IMAGE})


class FileProcessingService:
    """Fetches and extracts this turn's attachments."""

    def __init__(
        self,
        *,
        settings: FileProcessingSettings,
        fetcher: FileFetcher,
        vision_model: BaseChatModel,
    ) -> None:
        """Bind the pipeline's collaborators."""
        self._settings = settings
        self._fetcher = fetcher
        self._vision_model = vision_model

    async def run(self, references: list[FileReference]) -> list[FileAttachment]:
        """Process every attachment, preserving inbound order."""
        if not references:
            return []
        accepted = sorted(references, key=lambda ref: ref.index)[: self._settings.max_files]
        if len(accepted) < len(references):
            logger.warning(
                "Dropping %d attachments over the per-turn limit of %d",
                len(references) - len(accepted),
                self._settings.max_files,
            )
        attachments = await asyncio.gather(*(self._process(ref) for ref in accepted))
        return sorted(attachments, key=lambda item: item.reference.index)

    async def _process(self, reference: FileReference) -> FileAttachment:
        """Fetch, detect and extract one attachment."""
        try:
            fetched = await self._fetcher.fetch(reference)
        except FileFetchError as exc:
            return FileAttachment(
                reference=reference,
                result=ExtractionResult(success=False, error=exc.message, error_code=exc.code),
            )

        kind = detect_kind(fetched.content, reference.filename, reference.mime_type)
        max_chars = self._settings.max_chars_per_file
        visual: bytes | None = None

        if kind in _TEXT_KINDS:
            result = extract_text(fetched, kind, max_chars=max_chars)
        elif kind is FileKind.SPREADSHEET:
            result = extract_spreadsheet(fetched, max_chars=max_chars)
        elif kind in _VISION_KINDS:
            looked_at = self._clamped(fetched, kind)
            visual = looked_at.content
            text, truncated = pdf_text(visual, max_chars) if kind is FileKind.PDF else ("", False)
            result = ExtractionResult(
                content=text,
                extraction_method="inline-document",
                content_format="markdown" if kind is FileKind.PDF else "text",
                truncated=truncated,
            )
        else:
            # An extractor that cannot read this would invent a result.
            result = ExtractionResult(
                success=False,
                error=f"{reference.filename} is not a supported file type",
                error_code=ExtractionErrorCode.UNSUPPORTED_FILE_TYPE,
            )

        logger.info(
            "Attachment processed: %s kind=%s ok=%s chars=%d visual=%s",
            reference.filename,
            kind,
            result.success,
            len(result.content),
            visual is not None,
        )
        return FileAttachment(reference=reference, kind=kind, result=result, visual_content=visual)

    def _clamped(self, fetched: FetchedFile, kind: FileKind) -> FetchedFile:
        """Cut a PDF to the configured page window, leaving images untouched."""
        if kind is not FileKind.PDF:
            return fetched
        try:
            clamped, _ = clamp_pdf_pages(fetched.content, self._settings.vision_max_pages)
        except pypdf.errors.PyPdfError:
            return fetched
        return FetchedFile(reference=fetched.reference, content=clamped)

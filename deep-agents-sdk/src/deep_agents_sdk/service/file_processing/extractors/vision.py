"""PDF and image attachments, read by the model itself."""

from __future__ import annotations

import base64
import re
import unicodedata
from io import BytesIO

import pypdf
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pypdf.errors import FileNotDecryptedError, PyPdfError

from deep_agents_sdk.models.file_processing import (
    ExtractionErrorCode,
    ExtractionResult,
    FetchedFile,
    FileKind,
)
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

PDF_MIME = "application/pdf"

_PROMPT = (
    "Extract all readable text from this document. Preserve structure: "
    "headings, tables, lists. Return only the extracted content — no commentary."
)

# Document names are limited to this set.
_SAFE_NAME = re.compile(r"[^A-Za-z0-9 \-()\[\]]+")


def _document_name(filename: str, index: int) -> str:
    """Build a safe document name."""
    cleaned = _SAFE_NAME.sub(" ", filename).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or f"attachment {index}"


def clamp_pdf_pages(content: bytes, max_pages: int) -> tuple[bytes, bool]:
    """Cut a PDF to its first *max_pages* pages."""
    reader = pypdf.PdfReader(BytesIO(content))
    if len(reader.pages) <= max_pages:
        return content, False
    writer = pypdf.PdfWriter()
    for page in reader.pages[:max_pages]:
        writer.add_page(page)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue(), True


def pdf_text(content: bytes, max_chars: int) -> tuple[str, bool]:
    """Extract a PDF's text layer, one section per page, NFKC-normalised."""
    try:
        reader = pypdf.PdfReader(BytesIO(content))
        pages = [
            unicodedata.normalize("NFKC", page.extract_text() or "").strip()
            for page in reader.pages
        ]
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("PDF text extraction failed: %s", exc)
        return "", False
    if not any(pages):
        return "", False
    text = "\n\n".join(f"## page {number}\n{page}" for number, page in enumerate(pages, 1))
    return text[:max_chars], len(text) > max_chars


def _failure(method: str, message: str, code: ExtractionErrorCode) -> ExtractionResult:
    """Build a failed extraction result."""
    return ExtractionResult(success=False, extraction_method=method, error=message, error_code=code)


async def extract_with_vision(
    file: FetchedFile,
    kind: FileKind,
    *,
    model: BaseChatModel,
    max_chars: int,
    max_pages: int,
) -> ExtractionResult:
    """Transcribe a PDF or image using the configured model."""
    reference = file.reference
    content = file.content
    truncated = False

    if kind is FileKind.PDF:
        try:
            content, truncated = clamp_pdf_pages(content, max_pages)
        except FileNotDecryptedError:
            return _failure(
                "vision",
                f"{reference.filename} is password protected",
                ExtractionErrorCode.PASSWORD_REQUIRED,
            )
        except PyPdfError as exc:
            logger.warning("PDF could not be parsed: %s — %s", reference.filename, exc)
            return _failure(
                "vision",
                f"could not read {reference.filename} as a PDF",
                ExtractionErrorCode.EXTRACTION_FAILED,
            )
        block = {
            "type": "file",
            "source_type": "base64",
            "mime_type": PDF_MIME,
            "data": base64.b64encode(content).decode("ascii"),
            "filename": _document_name(reference.filename, reference.index),
        }
    else:
        block = {
            "type": "image",
            "source_type": "base64",
            "mime_type": reference.mime_type or "image/png",
            "data": base64.b64encode(content).decode("ascii"),
        }

    try:
        response = await model.ainvoke(
            [HumanMessage(content=[block, {"type": "text", "text": _PROMPT}])]
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Vision extraction failed: %s — %s", reference.filename, exc)
        return _failure(
            "vision",
            f"could not extract {reference.filename}",
            ExtractionErrorCode.EXTRACTION_FAILED,
        )

    text = response.text
    return ExtractionResult(
        content=text[:max_chars],
        content_format="markdown",
        extraction_method="vision",
        truncated=truncated or len(text) > max_chars,
    )

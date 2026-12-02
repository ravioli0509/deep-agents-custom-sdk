"""PDF and image transcription through the vision path."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import pypdf
import pytest
from langchain_core.messages import AIMessage

from deep_agents_sdk.models.file_processing import (
    ExtractionErrorCode,
    FetchedFile,
    FileKind,
    FileReference,
)
from deep_agents_sdk.service.file_processing.extractors.vision import (
    clamp_pdf_pages,
    extract_with_vision,
)


class _StubModel:
    """Captures the content blocks it was asked to transcribe."""

    def __init__(self, reply: str = "transcribed", error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.blocks: list[dict[str, Any]] = []

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        if self.error is not None:
            raise self.error
        self.blocks = list(messages[0].content)
        return AIMessage(content=self.reply)


def _pdf(pages: int = 1, password: str | None = None) -> bytes:
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    if password is not None:
        writer.encrypt(password)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _file(content: bytes, filename: str = "invoice.pdf", mime: str = "application/pdf"):
    return FetchedFile(
        reference=FileReference(
            file_id="f1",
            filename=filename,
            mime_type=mime,
            retrieval_url="https://files.test/f1",
            index=1,
        ),
        content=content,
    )


async def _run(file, kind, model, *, max_chars=1000, max_pages=20):
    return await extract_with_vision(
        file, kind, model=model, max_chars=max_chars, max_pages=max_pages
    )


class TestPdf:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_pdf_is_sent_as_a_document_block_and_transcribed(self):
        model = _StubModel(reply="INVOICE 5,500 JPY")

        result = await _run(_file(_pdf()), FileKind.PDF, model)

        assert result.success
        assert result.content == "INVOICE 5,500 JPY"
        assert model.blocks[0]["type"] == "file"
        assert model.blocks[0]["mime_type"] == "application/pdf"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_long_pdf_is_clamped_and_reported_as_truncated(self):
        # Sending every page costs tokens linearly and can exceed the request
        # size limit outright.
        model = _StubModel()

        result = await _run(_file(_pdf(pages=5)), FileKind.PDF, model, max_pages=2)

        sent = base64.b64decode(model.blocks[0]["data"])
        assert len(pypdf.PdfReader(BytesIO(sent)).pages) == 2
        assert result.truncated is True

    @pytest.mark.unit
    def test_a_short_pdf_is_passed_through_unclamped(self):
        original = _pdf(pages=2)
        clamped, truncated = clamp_pdf_pages(original, 5)
        assert clamped == original
        assert truncated is False

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_an_encrypted_pdf_is_named_as_password_protected(self):
        # A generic "could not read" would send the user looking for a corrupt
        # file instead of supplying a password.
        model = _StubModel()

        result = await _run(_file(_pdf(password="s3cret")), FileKind.PDF, model)

        assert result.error_code is ExtractionErrorCode.PASSWORD_REQUIRED

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_an_unparseable_pdf_fails_without_calling_the_model(self):
        model = _StubModel()

        result = await _run(_file(b"%PDF-1.4 truncated"), FileKind.PDF, model)

        assert result.error_code is ExtractionErrorCode.EXTRACTION_FAILED
        assert model.blocks == []

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_non_latin_filename_is_sanitised(self):
        # Document names are limited to outside [A-Za-z0-9 -()[]].
        model = _StubModel()

        await _run(_file(_pdf(), filename="請求書_2026年4月.pdf"), FileKind.PDF, model)

        assert model.blocks[0]["filename"].strip() != ""
        assert all(c.isalnum() or c in " -()[]" for c in model.blocks[0]["filename"])


class TestImage:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_an_image_is_sent_as_an_image_block_not_a_document(self):
        # Converse models these as different block types; sending the wrong
        # one is rejected by the API, not silently coerced.
        model = _StubModel(reply="RECEIPT 1,200")

        result = await _run(
            _file(b"\x89PNG\r\n\x1a\n", filename="r.png", mime="image/png"),
            FileKind.IMAGE,
            model,
        )

        assert model.blocks[0]["type"] == "image"
        assert model.blocks[0]["mime_type"] == "image/png"
        assert result.content == "RECEIPT 1,200"


class TestFailureIsolation:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_provider_error_is_returned_not_raised(self):
        # Raising would abort the whole turn over one unreadable attachment.
        model = _StubModel(error=RuntimeError("model throttled"))

        result = await _run(_file(_pdf()), FileKind.PDF, model)

        assert result.success is False
        assert result.error_code is ExtractionErrorCode.EXTRACTION_FAILED

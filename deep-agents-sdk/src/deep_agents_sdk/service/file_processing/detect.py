"""Decide which extractor handles an attachment."""

from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import PurePosixPath

from deep_agents_sdk.models.file_processing import FileKind

_PDF_MAGIC = b"%PDF-"
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"

_IMAGE_MAGIC: tuple[tuple[bytes, int | None], ...] = (
    (b"\x89PNG\r\n\x1a\n", None),
    (b"\xff\xd8\xff", None),
    (b"GIF87a", None),
    (b"GIF89a", None),
    (b"BM", None),
)

_EXTENSION_KINDS = {
    ".pdf": FileKind.PDF,
    ".xlsx": FileKind.SPREADSHEET,
    ".xlsm": FileKind.SPREADSHEET,
    ".xls": FileKind.SPREADSHEET,
    ".csv": FileKind.SPREADSHEET,
    ".tsv": FileKind.SPREADSHEET,
    ".md": FileKind.MARKDOWN,
    ".markdown": FileKind.MARKDOWN,
    ".txt": FileKind.TEXT_DOCUMENT,
    ".text": FileKind.TEXT_DOCUMENT,
    ".json": FileKind.TEXT_DOCUMENT,
    ".png": FileKind.IMAGE,
    ".jpg": FileKind.IMAGE,
    ".jpeg": FileKind.IMAGE,
    ".gif": FileKind.IMAGE,
    ".webp": FileKind.IMAGE,
    ".bmp": FileKind.IMAGE,
}


def _zip_kind(content: bytes) -> FileKind | None:
    """Classify a ZIP container by the member files an OOXML workbook has."""
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            names = set(archive.namelist())
    except (zipfile.BadZipFile, OSError):
        return None
    if "xl/workbook.xml" in names or any(n.startswith("xl/") for n in names):
        return FileKind.SPREADSHEET
    return None


def detect_kind(content: bytes, filename: str, mime_type: str | None) -> FileKind:
    """Classify an attachment for extractor routing."""
    if content.startswith(_PDF_MAGIC):
        return FileKind.PDF
    for magic, _ in _IMAGE_MAGIC:
        if content.startswith(magic):
            return FileKind.IMAGE
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return FileKind.IMAGE
    if content.startswith(_OLE2_MAGIC):
        return FileKind.SPREADSHEET
    if content.startswith(_ZIP_MAGIC):
        zipped = _zip_kind(content)
        if zipped is not None:
            return zipped

    extension = PurePosixPath(filename).suffix.lower()
    by_extension = _EXTENSION_KINDS.get(extension)
    if by_extension is not None:
        return by_extension

    declared = (mime_type or "").lower()
    if declared.startswith("image/"):
        return FileKind.IMAGE
    if declared == "application/pdf":
        return FileKind.PDF
    if declared.startswith("text/"):
        return FileKind.TEXT_DOCUMENT
    return FileKind.UNKNOWN

"""Spreadsheet attachments rendered as markdown tables."""

from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath

import pandas as pd

from deep_agents_sdk.models.file_processing import (
    ExtractionErrorCode,
    ExtractionResult,
    FetchedFile,
)
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_DELIMITED = {".csv": ",", ".tsv": "\t"}
# Japanese exports are usually cp932. UTF-8 is tried first.
_ENCODINGS = ("utf-8-sig", "cp932")
# Line 1 is the header. "3行目" is the second data row.
_ROW_COLUMN = "行"
_FIRST_DATA_LINE = 2


def _read_delimited(content: bytes, delimiter: str) -> pd.DataFrame:
    """Read a delimited file as text, trying each supported encoding."""
    error: UnicodeDecodeError | None = None
    for encoding in _ENCODINGS:
        try:
            return pd.read_csv(
                BytesIO(content),
                sep=delimiter,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
            )
        except UnicodeDecodeError as exc:
            error = exc
    assert error is not None
    raise error


def _frames(file: FetchedFile) -> dict[str, pd.DataFrame]:
    """Read every sheet, or the single table of a delimited file."""
    extension = PurePosixPath(file.reference.filename).suffix.lower()
    delimiter = _DELIMITED.get(extension)
    if delimiter is not None:
        return {"Sheet1": _read_delimited(file.content, delimiter)}
    engine = "xlrd" if extension == ".xls" else "openpyxl"
    sheets = pd.read_excel(
        BytesIO(file.content), sheet_name=None, engine=engine, dtype=str, keep_default_na=False
    )
    return dict(sheets)


def extract_spreadsheet(file: FetchedFile, *, max_chars: int) -> ExtractionResult:
    """Render a spreadsheet as markdown."""
    try:
        frames = _frames(file)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Spreadsheet extraction failed: %s — %s", file.reference.filename, exc)
        return ExtractionResult(
            success=False,
            extraction_method="pandas",
            error=f"could not read {file.reference.filename} as a spreadsheet",
            error_code=ExtractionErrorCode.EXTRACTION_FAILED,
        )

    sections: list[str] = []
    for name, frame in frames.items():
        numbered = frame.copy()
        numbered.insert(0, _ROW_COLUMN, range(_FIRST_DATA_LINE, _FIRST_DATA_LINE + len(frame)))
        sections.append(f"## {name}\n\n{numbered.to_markdown(index=False, disable_numparse=True)}")
    text = "\n\n".join(sections)
    return ExtractionResult(
        content=text[:max_chars],
        content_format="markdown",
        extraction_method="pandas",
        truncated=len(text) > max_chars,
    )

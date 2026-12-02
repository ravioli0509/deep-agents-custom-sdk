"""Progress labels streamed from harness code, not from the model."""

from __future__ import annotations

from collections.abc import Callable

from langgraph.config import get_stream_writer

PROGRESS_KEY = "progress"


def progress_writer() -> Callable[[str], None]:
    """Return a function that streams a progress label, or does nothing."""
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return lambda _label: None

    def write(label: str) -> None:
        writer({PROGRESS_KEY: label})

    return write

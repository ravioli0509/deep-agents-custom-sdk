"""Inbound attachment handling: fetch, detect, extract, present."""

from deep_agents_sdk.service.file_processing.detect import detect_kind
from deep_agents_sdk.service.file_processing.manifest import (
    attachment_blocks,
    attachment_texts,
    manifest_text,
)
from deep_agents_sdk.service.file_processing.service import FileProcessingService

__all__ = [
    "FileProcessingService",
    "attachment_blocks",
    "attachment_texts",
    "detect_kind",
    "manifest_text",
]

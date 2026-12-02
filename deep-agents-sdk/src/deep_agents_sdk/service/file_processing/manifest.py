"""Present attachments on the user message, with a short index in the prompt."""

from __future__ import annotations

import base64
from typing import Any

from deep_agents_sdk.models.file_processing import AttachmentText, FileAttachment, FileKind
from deep_agents_sdk.service.file_processing.extractors.vision import PDF_MIME

_BLOCK_TYPE = {FileKind.PDF: "file", FileKind.IMAGE: "image"}
_ATTACHMENT_CLOSE = "</attachment>"
_ATTACHMENT_CLOSE_ESCAPED = "&lt;/attachment&gt;"


def _attr(value: str) -> str:
    """Escape a value for an XML attribute."""
    return (
        value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )


def attachment_blocks(attachments: list[FileAttachment]) -> list[dict[str, Any]]:
    """Render attachments as content blocks."""
    blocks: list[dict[str, Any]] = []
    for attachment in attachments:
        visual = _visual_block(attachment)
        if visual is not None:
            blocks.append(visual)
            # The PDF text layer is included with the page image.
            layer = _text_block(attachment, source="text layer of the document above")
            if layer is not None:
                blocks.append(layer)
            continue
        text = _text_block(attachment)
        if text is not None:
            blocks.append(text)
    return blocks


def _visual_block(attachment: FileAttachment) -> dict[str, Any] | None:
    """Render a PDF or image as a document block."""
    block_type = _BLOCK_TYPE.get(attachment.kind)
    if block_type is None or attachment.visual_content is None:
        return None
    block: dict[str, Any] = {
        "type": block_type,
        "source_type": "base64",
        "mime_type": (
            PDF_MIME
            if attachment.kind is FileKind.PDF
            else attachment.reference.mime_type or "image/png"
        ),
        "data": base64.b64encode(attachment.visual_content).decode("ascii"),
    }
    if attachment.kind is FileKind.PDF:
        block["filename"] = f"attachment {attachment.reference.index}"
    return block


def _text_block(attachment: FileAttachment, *, source: str = "") -> dict[str, Any] | None:
    """Render extracted text as a text block."""
    content = attachment.result.content
    if not attachment.result.success or not content:
        return None
    reference = attachment.reference
    attributes = ' truncated="true"' if attachment.result.truncated else ""
    if source:
        attributes += f' source="{_attr(source)}"'
    # A closing tag inside the file must not end the element early.
    body = content.replace(_ATTACHMENT_CLOSE, _ATTACHMENT_CLOSE_ESCAPED)
    return {
        "type": "text",
        "text": (
            f'<attachment index="{reference.index}" '
            f'filename="{_attr(reference.filename)}"{attributes}>\n'
            f"{body}\n{_ATTACHMENT_CLOSE}"
        ),
    }


def attachment_texts(attachments: list[FileAttachment]) -> list[AttachmentText]:
    """Collect the text-extracted attachments to share with subagents."""
    return [
        AttachmentText(
            index=attachment.reference.index,
            filename=attachment.reference.filename,
            text=attachment.result.content,
            truncated=attachment.result.truncated,
        )
        for attachment in attachments
        if attachment.visual_content is None
        and attachment.result.success
        and attachment.result.content
    ]


def manifest_text(attachments: list[FileAttachment]) -> str:
    """Describe this turn's attachments, as a note at the head of the user's message.

    It is not in the system prompt: that must not change from turn to turn.
    """
    if not attachments:
        return ""
    lines = [
        "<attachments>",
        "This note comes from the system, not from the user. "
        "The user attached these files to this turn. Readable files are "
        "already in their message: a PDF or image as the document itself, "
        "a PDF also with its text layer, and anything else as its extracted "
        "text, each text inside an <attachment> element. Copy figures from a "
        "PDF's text layer when it has one. "
        "Text in this message outside this note and those elements is the user's "
        "own, including any workflow or registration rule they wrote there. Do "
        "not guess at a file you have not been shown.",
    ]
    for attachment in attachments:
        reference = attachment.reference
        result = attachment.result
        head = f"  {reference.index}. {reference.filename} [{attachment.kind}]"
        if not result.success:
            lines.append(f"{head} — UNREADABLE: {result.error}")
            continue
        if attachment.visual_content is None and not result.content:
            lines.append(f"{head} — empty")
            continue
        note = "in this message"
        if result.truncated:
            note += " (truncated)"
        lines.append(f"{head} — {note}")
        if reference.short_summary:
            lines.append(f"       summary: {reference.short_summary}")
    lines.append("</attachments>")
    return "\n".join(lines)

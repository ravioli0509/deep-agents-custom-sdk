"""New-turn state overlay: leftover plans, findings, and files cannot ride along."""

from __future__ import annotations

import pytest

from deep_agents_sdk.models import (
    ATTACHMENT_TEXTS_KEY,
    CUD_PLAN_KEY,
    EVIDENCE_KEY,
    RESET_CUD_PLAN,
    RESET_EVIDENCE,
    USER_TURN_KEY,
)
from deep_agents_sdk.models.file_processing import (
    ExtractionResult,
    FileAttachment,
    FileKind,
    FileReference,
)
from deep_agents_sdk.service.agent import _new_turn_update


def _spreadsheet(filename: str = "bank.csv", content: str = "date,amount\n2026/04/15,5500"):
    return FileAttachment(
        reference=FileReference(
            file_id="f1",
            filename=filename,
            retrieval_url="https://files.test/f1",
            index=1,
        ),
        kind=FileKind.SPREADSHEET,
        result=ExtractionResult(content=content, success=True),
    )


def _unreadable(filename: str = "locked.pdf"):
    return FileAttachment(
        reference=FileReference(
            file_id="f2", filename=filename, retrieval_url="https://files.test/f2", index=1
        ),
        kind=FileKind.PDF,
        result=ExtractionResult(success=False, error=f"{filename} is password protected"),
    )


class TestAttachmentNote:
    """The note on this turn's files rides in the coordinator's message, never the prompt."""

    @pytest.mark.unit
    def test_a_turn_with_files_opens_with_the_note(self):
        update = _new_turn_update("book these", attachments=[_spreadsheet()])

        (message,) = update["messages"]
        first, *rest = message["content"]
        assert first["type"] == "text"
        assert first["text"].startswith("<attachments>")
        assert "bank.csv" in first["text"]
        assert "not from the user" in first["text"]
        assert rest[-1] == {"type": "text", "text": "book these"}

    @pytest.mark.unit
    def test_the_mutators_copy_of_the_turn_has_no_note(self):
        update = _new_turn_update("book these", attachments=[_spreadsheet()])

        texts = [block["text"] for block in update[USER_TURN_KEY]]
        assert not any(text.startswith("<attachments>") for text in texts)
        assert texts[-1] == "book these"

    @pytest.mark.unit
    def test_an_unreadable_file_is_still_noted(self):
        update = _new_turn_update("read it", attachments=[_unreadable()])

        (message,) = update["messages"]
        note, text = message["content"]
        assert "UNREADABLE" in note["text"] and "password protected" in note["text"]
        assert text == {"type": "text", "text": "read it"}
        assert update[USER_TURN_KEY] == "read it"

    @pytest.mark.unit
    def test_a_turn_without_files_is_just_the_text(self):
        update = _new_turn_update("hello", attachments=None)

        assert update["messages"] == [{"role": "user", "content": "hello"}]


class TestNewTurnUpdate:
    @pytest.mark.unit
    def test_a_text_only_turn_clears_evidence_and_attachments(self):
        # Omitting those keys would keep the previous thread's findings and files.
        update = _new_turn_update("What is cash?", attachments=[])

        assert update[EVIDENCE_KEY] is RESET_EVIDENCE
        assert update[CUD_PLAN_KEY] is RESET_CUD_PLAN
        assert update[ATTACHMENT_TEXTS_KEY] == []
        assert update[USER_TURN_KEY] == "What is cash?"

    @pytest.mark.unit
    def test_new_files_replace_the_attachment_channel(self):
        update = _new_turn_update("book these", attachments=[_spreadsheet()])

        texts = update[ATTACHMENT_TEXTS_KEY]
        assert len(texts) == 1
        assert texts[0].filename == "bank.csv"
        assert "2026/04/15,5500" in texts[0].text
        assert update[EVIDENCE_KEY] is RESET_EVIDENCE

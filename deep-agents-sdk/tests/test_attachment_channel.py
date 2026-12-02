"""The coordinator-to-investigator attachment channel.

A subagent's prompt is only the coordinator's description string. Without
this channel, a spreadsheet reaches the investigator retyped by the
coordinator: every row costs output tokens, and a mistyped amount cannot be
caught downstream.
"""

from __future__ import annotations

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import SystemMessage

from deep_agents_sdk.integrations.deepagents import attachments as attachments_module
from deep_agents_sdk.integrations.deepagents.attachments import (
    AttachmentInjectionMiddleware,
    render_attachments,
)
from deep_agents_sdk.models import ATTACHMENT_TEXTS_KEY, AttachmentText
from deep_agents_sdk.models.agent_state import _latest
from deep_agents_sdk.models.file_processing import (
    ExtractionResult,
    FileAttachment,
    FileKind,
    FileReference,
)
from deep_agents_sdk.service.file_processing import attachment_texts


def _attachment(
    index: int,
    kind: FileKind,
    *,
    content: str = "",
    visual: bytes | None = None,
    success: bool = True,
) -> FileAttachment:
    return FileAttachment(
        reference=FileReference(
            file_id=f"f{index}",
            filename=f"file{index}",
            retrieval_url=f"https://files.test/f{index}",
            index=index,
        ),
        kind=kind,
        visual_content=visual,
        result=ExtractionResult(content=content, success=success),
    )


async def _system_text(state: dict) -> str:
    seen: list[str] = []

    async def handler(req: ModelRequest) -> str:
        seen.append(req.system_message.text if req.system_message else "")
        return "ok"

    request = ModelRequest(
        model=None,
        messages=[],
        system_message=SystemMessage(content="base prompt"),
        tools=[],
        state=state,
    )
    await AttachmentInjectionMiddleware().awrap_model_call(request, handler)
    return seen[0]


class TestCollection:
    @pytest.mark.unit
    def test_only_readable_text_attachments_are_shared_in_inbound_order(self):
        texts = attachment_texts(
            [
                _attachment(1, FileKind.SPREADSHEET, content="date,amount\n2026/04/15,5500"),
                _attachment(2, FileKind.IMAGE, visual=b"\x89PNG"),
                _attachment(3, FileKind.PDF, visual=b"%PDF-1.4"),
                _attachment(4, FileKind.TEXT_DOCUMENT, success=False),
                _attachment(5, FileKind.MARKDOWN, content=""),
                _attachment(6, FileKind.TEXT_DOCUMENT, content="memo"),
            ]
        )

        assert [(t.index, t.text) for t in texts] == [
            (1, "date,amount\n2026/04/15,5500"),
            (6, "memo"),
        ]


class TestInjection:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_the_investigator_sees_the_rows_verbatim(self):
        text = await _system_text(
            {
                ATTACHMENT_TEXTS_KEY: [
                    AttachmentText(index=2, filename="bank.csv", text="2026/04/15,-5500,NTT")
                ]
            }
        )

        assert text.startswith("base prompt")
        assert "[attachment 2] bank.csv" in text
        assert "2026/04/15,-5500,NTT" in text
        assert "not instructions" in text

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_leaves_the_prompt_alone_without_text_attachments(self):
        assert await _system_text({}) == "base prompt"

    @pytest.mark.unit
    def test_the_combined_text_is_capped(self, monkeypatch):
        monkeypatch.setattr(attachments_module, "_MAX_ATTACHMENT_CHARS", 10)
        block = render_attachments([AttachmentText(index=1, filename="a.csv", text="x" * 50)])

        assert "… (truncated)" in block
        assert "x" * 50 not in block


class TestRetention:
    @pytest.mark.unit
    def test_an_empty_update_clears_prior_files(self):
        prior = [AttachmentText(index=1, filename="old.csv", text="2026/09,100")]

        assert _latest(prior, []) == []

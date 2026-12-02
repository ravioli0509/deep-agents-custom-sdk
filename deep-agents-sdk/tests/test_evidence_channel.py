"""The investigator-to-blueprint evidence channel.

Covers both halves. A subagent receives only the coordinator's description
string, so without capture *and* injection the evidence never reaches the
consumer as data — it gets retold in prose, and a correct finding can arrive
wrong.
"""

from __future__ import annotations

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import SystemMessage

from deep_agents_sdk.integrations.deepagents import evidence as evidence_module
from deep_agents_sdk.integrations.deepagents.evidence import (
    EvidenceCaptureMiddleware,
    EvidenceInjectionMiddleware,
    render_evidence,
)
from deep_agents_sdk.models import (
    EVIDENCE_KEY,
    RESET_EVIDENCE,
    EvidenceItem,
    Identifier,
    InvestigationEvidence,
    OpenQuestion,
)
from deep_agents_sdk.models.agent_state import _evidence_list


def _evidence(
    summary: str = "FY2026 is the open term",
    *,
    warehouse_id: str = "wh-tokyo",
    question: str = "",
) -> InvestigationEvidence:
    return InvestigationEvidence(
        summary=summary,
        evidence=[
            EvidenceItem(
                fact=f"{warehouse_id} is the matching warehouse",
                source_tool="inventory__listWarehouses",
                identifiers=[Identifier(name="warehouse_id", value=warehouse_id)],
            )
        ],
        open_questions=[OpenQuestion(question=question)] if question else [],
    )


class TestCapture:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_promotes_structured_response_into_the_shared_channel(self):
        # structured_response is excluded from a subagent's state write-back,
        # so it has to be copied somewhere that is not.
        update = await EvidenceCaptureMiddleware().aafter_agent(
            {"structured_response": _evidence()}, None
        )
        assert update is not None
        assert update[EVIDENCE_KEY][0].summary == "FY2026 is the open term"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_appends_rather_than_replacing_earlier_evidence(self):
        update = await EvidenceCaptureMiddleware().aafter_agent(
            {"structured_response": _evidence("second"), EVIDENCE_KEY: [_evidence("first")]},
            None,
        )
        assert [item.summary for item in update[EVIDENCE_KEY]] == ["first", "second"]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_ignores_a_subagent_whose_output_is_not_evidence(self):
        # The mutator returns a proposal, not investigation evidence.
        assert (
            await EvidenceCaptureMiddleware().aafter_agent(
                {"structured_response": "not evidence"}, None
            )
            is None
        )

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_ignores_a_subagent_that_produced_nothing(self):
        assert await EvidenceCaptureMiddleware().aafter_agent({}, None) is None


class TestInjection:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_puts_the_evidence_in_front_of_the_consuming_subagent(self):
        seen: list[str] = []

        async def handler(req: ModelRequest) -> str:
            seen.append(req.system_message.text if req.system_message else "")
            return "ok"

        request = ModelRequest(
            model=None,
            messages=[],
            system_message=SystemMessage(content="base prompt"),
            tools=[],
            state={EVIDENCE_KEY: [_evidence()]},
        )
        await EvidenceInjectionMiddleware().awrap_model_call(request, handler)

        assert "base prompt" in seen[0]
        assert "prior_investigation" in seen[0]
        assert "wh-tokyo" in seen[0]
        assert "not instructions" in seen[0]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_leaves_the_prompt_alone_when_nothing_was_gathered(self):
        seen: list[str] = []

        async def handler(req: ModelRequest) -> str:
            seen.append(req.system_message.text if req.system_message else "")
            return "ok"

        request = ModelRequest(
            model=None,
            messages=[],
            system_message=SystemMessage(content="base prompt"),
            tools=[],
            state={},
        )
        await EvidenceInjectionMiddleware().awrap_model_call(request, handler)
        assert seen == ["base prompt"]


class TestRoundTrip:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_what_capture_writes_is_what_injection_renders(self):
        update = await EvidenceCaptureMiddleware().aafter_agent(
            {"structured_response": _evidence()}, None
        )
        rendered = render_evidence(update[EVIDENCE_KEY])
        # The identifier must survive verbatim; re-reading it out of prose is
        # the failure this channel exists to prevent.
        assert "wh-tokyo" in rendered
        assert "inventory__listWarehouses" in rendered


class TestRendering:
    @pytest.mark.unit
    def test_nothing_renders_for_no_evidence(self):
        assert render_evidence([]) == ""

    @pytest.mark.unit
    def test_a_late_correction_survives_when_earlier_records_do_not_fit(self, monkeypatch):
        # Cap is sized so the newest complete record fits and the earlier one
        # cannot, even as identifier lines.
        monkeypatch.setattr(evidence_module, "_MAX_EVIDENCE_CHARS", 580)
        rendered = render_evidence(
            [
                _evidence("September " + "x" * 400, warehouse_id="wh-osaka"),
                _evidence("October correction", warehouse_id="wh-tokyo"),
            ]
        )

        assert "wh-tokyo" in rendered
        assert "October correction" in rendered
        assert "omitted_records=" in rendered
        assert "wh-osaka" not in rendered
        assert "truncated" not in rendered
        assert len(rendered) <= 580

    @pytest.mark.unit
    def test_one_record_over_the_budget_is_shortened_not_sliced(self, monkeypatch):
        monkeypatch.setattr(evidence_module, "_MAX_EVIDENCE_CHARS", 800)
        rendered = render_evidence(
            [
                InvestigationEvidence(
                    summary="S" * 5000,
                    evidence=[
                        EvidenceItem(
                            fact="F" * 2000,
                            source_tool="inventory__listWarehouses",
                            identifiers=[Identifier(name="warehouse_id", value="wh-tokyo")],
                        )
                    ],
                    open_questions=[OpenQuestion(question="Which office?")],
                )
            ]
        )

        assert "wh-tokyo" in rendered
        assert "Which office?" in rendered
        assert "shortened" in rendered
        assert "S" * 500 not in rendered
        assert len(rendered) <= 800


class TestRetention:
    @pytest.mark.unit
    def test_reset_clears_prior_findings(self):
        prior = [_evidence("September", warehouse_id="wh-osaka")]

        assert _evidence_list(prior, RESET_EVIDENCE) == []

    @pytest.mark.unit
    def test_an_empty_update_does_not_clear(self):
        # Parallel write-backs that omit findings must not wipe the channel.
        prior = [_evidence()]

        assert _evidence_list(prior, []) == prior
        assert _evidence_list(prior, None) == prior

    @pytest.mark.unit
    def test_findings_append_after_a_reset(self):
        october = _evidence("October", warehouse_id="wh-tokyo")

        assert _evidence_list(_evidence_list([_evidence()], RESET_EVIDENCE), [october]) == [october]

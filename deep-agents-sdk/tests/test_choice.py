"""Pick-list requests at the A2A boundary and the ask_user tool."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from a2a.types import Part
from pydantic import SecretStr
from tool_fixtures import mcp_tool

from deep_agents_sdk.config import AgentConfig, ModelConfig, SubagentConfig
from deep_agents_sdk.core.a2a_executor import _data_value
from deep_agents_sdk.core.consent_bridge import (
    choice_requests_from_interrupt,
    choice_resume,
)
from deep_agents_sdk.integrations.deepagents import builder
from deep_agents_sdk.integrations.deepagents.ask_user import (
    ASK_USER_TOOL,
    ask_user,
    ask_user_tool,
    labels_from_resume,
)
from deep_agents_sdk.integrations.deepagents.change_set import SUBMIT_CHANGE_SET_TOOL
from deep_agents_sdk.integrations.deepagents.middleware import UsageLedger
from deep_agents_sdk.models import (
    CHOICE_INTERRUPT_KIND,
    CHOICE_REQUEST_KIND,
    ChoiceRequest,
    ChoiceResponse,
)


def _interrupt(question: str = "Which partner?", options: list[str] | None = None) -> dict:
    labels = options or ["Alpha", "Beta"]
    return {
        "kind": CHOICE_INTERRUPT_KIND,
        "question": question,
        "options": [{"id": str(i), "label": label} for i, label in enumerate(labels)],
        "allow_multiple": False,
    }


class TestRequestsFromInterrupt:
    @pytest.mark.unit
    def test_a_choice_interrupt_becomes_one_request(self):
        requests = choice_requests_from_interrupt(_interrupt(), interrupt_id="abc")
        assert len(requests) == 1
        assert requests[0].request_id == "abc"
        assert [option.label for option in requests[0].options] == ["Alpha", "Beta"]

    @pytest.mark.unit
    def test_a_consent_interrupt_is_not_a_choice(self):
        assert (
            choice_requests_from_interrupt(
                {"action_requests": [{"name": "submit_change_set"}]}, interrupt_id="0"
            )
            == []
        )

    @pytest.mark.unit
    def test_fewer_than_two_options_is_not_a_choice(self):
        payload = _interrupt(options=["only"])
        payload["options"] = [{"id": "0", "label": "only"}]
        assert choice_requests_from_interrupt(payload, interrupt_id="0") == []


class TestResume:
    @pytest.mark.unit
    def test_a_single_request_resumes_with_the_selected_ids(self):
        requests = choice_requests_from_interrupt(_interrupt(), interrupt_id="abc")
        responses = [ChoiceResponse(request_id="abc", selected=["1"])]
        assert choice_resume(requests, responses) == ["1"]

    @pytest.mark.unit
    def test_an_unanswered_request_resumes_empty_not_skipped(self):
        requests = choice_requests_from_interrupt(_interrupt(), interrupt_id="abc")
        assert choice_resume(requests, []) == []

    @pytest.mark.unit
    def test_several_requests_resume_by_interrupt_id(self):
        first = choice_requests_from_interrupt(_interrupt("A?"), interrupt_id="a")
        second = choice_requests_from_interrupt(_interrupt("B?"), interrupt_id="b")
        payload = choice_resume(
            first + second,
            [ChoiceResponse(request_id="b", selected=["0"])],
        )
        assert payload == {"a": [], "b": ["0"]}


class TestWireShape:
    @pytest.mark.unit
    def test_request_serialises_to_the_hyphenated_keys_the_client_reads(self):
        request = ChoiceRequest.model_validate(
            {
                "request-id": "0",
                "question": "Which partner?",
                "options": [{"id": "0", "label": "A"}, {"id": "1", "label": "B"}],
            }
        )
        data = request.to_part_data()
        assert data["kind"] == CHOICE_REQUEST_KIND
        assert set(data["data"]) >= {"request-id", "question", "options", "allow-multiple"}

    @pytest.mark.unit
    def test_response_parses_the_hyphenated_keys_the_client_sends(self):
        response = ChoiceResponse.model_validate({"request-id": "0", "option-ids": ["1"]})
        assert response.request_id == "0"
        assert response.selected == ["1"]

    @pytest.mark.unit
    def test_request_fits_in_an_a2a_data_part(self):
        request = ChoiceRequest.model_validate(
            {
                "request_id": "0",
                "question": "Which partner?",
                "options": [{"id": "0", "label": "A"}, {"id": "1", "label": "B"}],
            }
        )
        part = Part(data=_data_value(request.to_part_data()))
        assert part.data.struct_value.fields["kind"].string_value == CHOICE_REQUEST_KIND


class TestLabelsFromResume:
    @pytest.mark.unit
    def test_ids_map_to_labels(self):
        options = [{"id": "0", "label": "Alpha"}, {"id": "1", "label": "Beta"}]
        assert labels_from_resume(options, ["1"]) == ["Beta"]

    @pytest.mark.unit
    def test_a_label_is_accepted_verbatim(self):
        options = [{"id": "0", "label": "Alpha"}, {"id": "1", "label": "Beta"}]
        assert labels_from_resume(options, ["Alpha"]) == ["Alpha"]

    @pytest.mark.unit
    def test_unknown_ids_are_dropped(self):
        options = [{"id": "0", "label": "Alpha"}, {"id": "1", "label": "Beta"}]
        assert labels_from_resume(options, ["9"]) == []


class TestAskUserTool:
    @pytest.mark.unit
    def test_interrupt_payload_lists_options(self, monkeypatch):
        seen: dict = {}

        def fake_interrupt(value: object) -> list[str]:
            seen["value"] = value
            return ["1"]

        monkeypatch.setattr(
            "deep_agents_sdk.integrations.deepagents.ask_user.interrupt", fake_interrupt
        )
        assert ask_user("Which partner?", ["Alpha", "Beta"]) == "Beta"
        assert seen["value"]["kind"] == CHOICE_INTERRUPT_KIND
        assert [item["label"] for item in seen["value"]["options"]] == ["Alpha", "Beta"]

    @pytest.mark.unit
    def test_duplicate_options_are_collapsed(self, monkeypatch):
        monkeypatch.setattr(
            "deep_agents_sdk.integrations.deepagents.ask_user.interrupt",
            lambda value: ["0"],
        )
        assert ask_user("Which?", ["Alpha", "Alpha", "Beta"]) == "Alpha"

    @pytest.mark.unit
    def test_one_option_does_not_pause(self):
        assert ask_user("Which?", ["only"]) == "ask_user needs at least two distinct options."

    @pytest.mark.unit
    def test_multiple_choices_are_joined(self, monkeypatch):
        monkeypatch.setattr(
            "deep_agents_sdk.integrations.deepagents.ask_user.interrupt",
            lambda value: ["0", "1"],
        )
        assert ask_user("Which?", ["A", "B", "C"], allow_multiple=True) == "A\nB"

    @pytest.mark.unit
    def test_the_coordinator_sees_ask_user_and_it_is_not_an_approval_gate(self, monkeypatch):
        captured: dict = {}
        monkeypatch.setattr(
            builder, "create_deep_agent", lambda **kw: captured.update(kw) or MagicMock()
        )

        builder.build_agent(
            tools=[mcp_tool("listWarehouses", "read"), mcp_tool("createItem", "create")],
            mutating=frozenset({"inventory__createItem"}),
            model_config=ModelConfig(
                api_key=SecretStr("sk-ant-test"),
                anthropic_model_id="claude-sonnet-5",
            ),
            agent_config=AgentConfig(mutations="change_set"),
            subagent_config=SubagentConfig(investigator=False, mutator=False),
            system_prompt="x",
            usage=UsageLedger(),
            mutation_attempts=[],
            checkpointer=MagicMock(),
        )

        names = [tool.name for tool in captured["tools"]]
        assert ASK_USER_TOOL in names
        assert captured["interrupt_on"].get(ASK_USER_TOOL) is None
        assert captured["interrupt_on"][SUBMIT_CHANGE_SET_TOOL] is True
        assert ask_user_tool().name == ASK_USER_TOOL

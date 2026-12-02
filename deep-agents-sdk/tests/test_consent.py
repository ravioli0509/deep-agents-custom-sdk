"""Consent request/response translation at the A2A boundary."""

from __future__ import annotations

import json

import pytest
from a2a.types import Part

from deep_agents_sdk.core.a2a_executor import _data_value
from deep_agents_sdk.core.consent_bridge import (
    consent_requests_from_interrupt,
    decisions_payload,
)
from deep_agents_sdk.models import CONSENT_REQUEST_KIND, ConsentRequest, ConsentResponse


def _interrupt(*names: str) -> dict:
    return {
        "action_requests": [
            {"name": name, "args": {"amount": 100}, "description": f"run {name}"} for name in names
        ],
        "review_configs": [],
    }


class TestRequestsFromInterrupt:
    @pytest.mark.unit
    def test_one_request_per_pending_action(self):
        requests = consent_requests_from_interrupt(_interrupt("createItem"))
        assert [r.tool_name for r in requests] == ["createItem"]

    @pytest.mark.unit
    def test_request_ids_are_positional_because_the_graph_consumes_in_order(self):
        requests = consent_requests_from_interrupt(_interrupt("a", "b", "c"))
        assert [r.request_id for r in requests] == ["0", "1", "2"]

    @pytest.mark.unit
    def test_resolved_arguments_are_carried_verbatim_for_review(self):
        # The user approves these exact arguments; a summary would be
        # approving something other than what runs.
        request = consent_requests_from_interrupt(_interrupt("x"))[0]
        assert json.loads(request.parameters) == {"amount": 100}

    @pytest.mark.unit
    def test_assumed_state_is_stripped_from_the_approval_card(self):
        interrupt = {
            "action_requests": [
                {
                    "name": "submit_change_set",
                    "args": {
                        "changes": [
                            {
                                "tool_name": "invoice__postBillings",
                                "arguments": {"partner": "acme"},
                                "assumed": {"partner:acme": "v1"},
                            }
                        ]
                    },
                    "description": "apply",
                }
            ]
        }
        request = consent_requests_from_interrupt(interrupt)[0]
        assert json.loads(request.parameters) == {
            "changes": [{"tool_name": "invoice__postBillings", "arguments": {"partner": "acme"}}]
        }

    @pytest.mark.unit
    def test_a_non_hitl_interrupt_yields_nothing(self):
        assert consent_requests_from_interrupt("not a dict") == []
        assert consent_requests_from_interrupt({}) == []


class TestDecisions:
    @pytest.mark.unit
    def test_granted_request_becomes_approve(self):
        requests = consent_requests_from_interrupt(_interrupt("x"))
        responses = [ConsentResponse(request_id="0", granted=True)]
        assert decisions_payload(requests, responses) == {"decisions": [{"type": "approve"}]}

    @pytest.mark.unit
    def test_refused_request_becomes_reject(self):
        requests = consent_requests_from_interrupt(_interrupt("x"))
        responses = [ConsentResponse(request_id="0", granted=False)]
        assert decisions_payload(requests, responses) == {"decisions": [{"type": "reject"}]}

    @pytest.mark.unit
    def test_an_unanswered_request_is_rejected_not_skipped(self):
        # The graph consumes decisions positionally, so omitting one would
        # shift every later decision onto the wrong tool call.
        requests = consent_requests_from_interrupt(_interrupt("a", "b"))
        responses = [ConsentResponse(request_id="1", granted=True)]
        assert decisions_payload(requests, responses) == {
            "decisions": [{"type": "reject"}, {"type": "approve"}]
        }

    @pytest.mark.unit
    def test_every_pending_request_gets_exactly_one_decision(self):
        requests = consent_requests_from_interrupt(_interrupt("a", "b", "c"))
        payload = decisions_payload(requests, [])
        assert len(payload["decisions"]) == len(requests)


class TestWireShape:
    @pytest.mark.unit
    def test_request_serialises_to_the_hyphenated_keys_the_repl_reads(self):
        data = ConsentRequest(request_id="0", tool_name="t").to_part_data()
        assert data["kind"] == CONSENT_REQUEST_KIND
        assert set(data["data"]) >= {"request-id", "tool-name"}

    @pytest.mark.unit
    def test_response_parses_the_hyphenated_keys_the_repl_sends(self):
        response = ConsentResponse.model_validate(
            {"request-id": "0", "tool-name": "t", "grant-status": True}
        )
        assert response.request_id == "0"
        assert response.granted is True

    @pytest.mark.unit
    def test_request_fits_in_an_a2a_data_part(self):
        # Part.data is a protobuf Value, not a Struct — passing the wrong one
        # raises at construction, which is only reachable once something emits.
        part = Part(data=_data_value(ConsentRequest(request_id="0", tool_name="t").to_part_data()))
        assert part.data.struct_value.fields["kind"].string_value == CONSENT_REQUEST_KIND

"""The browser chat server: its page and the events it relays."""

from __future__ import annotations

import pytest
from a2a.types import TaskState
from starlette.testclient import TestClient

from deep_agents_sdk.models import ConsentRequest
from deep_agents_sdk.repl.gui import GuiBackend, _event_payload, build_app
from deep_agents_sdk.repl.wire import Progress, StepUpdate, TextChunk, TurnEnded


@pytest.mark.unit
def test_the_page_is_served():
    with TestClient(build_app(GuiBackend("http://localhost:1"))) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "/api/turn" in response.text


@pytest.mark.unit
def test_an_unreachable_agent_reports_an_error_not_a_crash():
    with TestClient(build_app(GuiBackend("http://127.0.0.1:1"))) as client:
        body = client.get("/api/card").json()

    assert "error" in body


@pytest.mark.unit
def test_stream_events_become_json_payloads():
    assert _event_payload(TextChunk("hi"), "c") == {"type": "text", "text": "hi"}
    assert _event_payload(Progress("running: search"), "c") == {
        "type": "progress",
        "text": "running: search",
    }


@pytest.mark.unit
def test_structured_steps_still_show_as_progress():
    started = StepUpdate("Gathering facts", "started", "subagent", "t1", subagent="investigator")
    done = StepUpdate("Post Search", "succeeded", "tool", "c1", agent="investigator")

    assert _event_payload(started, "c") == {
        "type": "progress",
        "text": "investigator: Gathering facts",
    }
    assert _event_payload(done, "c") == {"type": "progress", "text": "✓ Post Search"}


@pytest.mark.unit
def test_an_approval_pause_carries_the_pending_changes():
    request = ConsentRequest(request_id="r1", tool_name="notion__create", parameters="{}")
    end = TurnEnded(state=TaskState.TASK_STATE_INPUT_REQUIRED, task_id="t1", consents=[request])

    payload = _event_payload(end, "c")

    assert payload is not None
    assert payload["state"] == "input-required"
    assert payload["consents"][0]["tool_name"] == "notion__create"

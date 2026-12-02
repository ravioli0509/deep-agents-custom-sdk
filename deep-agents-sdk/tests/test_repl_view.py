"""The REPL's live turn view and approval card, rendered to plain text."""

from __future__ import annotations

import json

import pytest
from rich.console import Console

from deep_agents_sdk.models import ConsentRequest
from deep_agents_sdk.repl import ui
from deep_agents_sdk.repl.wire import StepUpdate


def _render(renderable: object) -> str:
    console = Console(width=100, record=True, force_terminal=False)
    console.print(renderable)
    return console.export_text()


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def view(clock: _Clock) -> ui.TurnView:
    return ui.TurnView(Console(width=100, force_terminal=False), "hana", clock=clock)


class TestTimeline:
    @pytest.mark.unit
    def test_a_subagents_tools_nest_under_it_with_durations(self, view, clock):
        view.step(StepUpdate("Gathering facts", "started", "subagent", "t1", "", "investigator"))
        clock.now = 0.5
        view.step(StepUpdate("Post Search", "started", "tool", "c1", "investigator"))
        clock.now = 1.7
        view.step(StepUpdate("Post Search", "succeeded", "tool", "c1", "investigator"))

        text = _render(view)

        assert "investigator  Gathering facts" in text
        assert "└ ✓  Post Search" in text
        assert "1.2s" in text
        assert "working" in text

    @pytest.mark.unit
    def test_a_note_shows_under_the_running_step(self, view):
        view.step(StepUpdate("Drafting", "started", "subagent", "t2", "", "mutator"))
        view.step(StepUpdate("5 drafted", "started", "note", "", "mutator"))

        assert "↳ 5 drafted" in _render(view)

    @pytest.mark.unit
    def test_a_failed_step_keeps_its_reason_after_the_fold(self, view):
        view.step(StepUpdate("Post Page", "started", "tool", "c1"))
        view.step(StepUpdate("Post Page", "failed", "tool", "c1", detail="parent not shared"))

        view.stop("done")
        text = _render(view)

        assert "✗ Post Page" in text
        assert "parent not shared" in text

    @pytest.mark.unit
    def test_a_pause_folds_into_waiting_for_you(self, view, clock):
        view.step(StepUpdate("Checking the plan", "started", "approval", "s1"))
        clock.now = 3.0

        view.stop("paused")
        text = _render(view)

        assert "⏸ waiting for you" in text
        assert "1 steps" in text or "1 step" in text
        assert "3.0s" in text

    @pytest.mark.unit
    def test_stop_twice_keeps_the_first_outcome(self, view):
        view.append("answer")

        assert view.stop("aborted") == "answer"
        assert view.stop("done") == "answer"
        assert "aborted" in _render(view)

    @pytest.mark.unit
    def test_a_server_without_steps_shows_its_text_progress(self, view):
        view.note("running: echo")

        assert "running: echo" in _render(view)


class TestReveal:
    """A burst of text (the API's answer after a tool result) appears at a reading pace."""

    @pytest.mark.unit
    def test_a_burst_is_revealed_gradually(self, view, clock):
        view.append("x" * 400)
        assert "xxxx" not in _render(view)

        clock.now = 0.1
        partial = _render(view).count("x")
        clock.now = 0.8
        full = _render(view).count("x")

        assert 0 < partial < 400
        assert full == 400

    @pytest.mark.unit
    def test_stop_shows_everything(self, view):
        view.append("final answer")

        assert view.stop("done") == "final answer"
        assert "final answer" in _render(view)


class TestApprovalCard:
    @pytest.mark.unit
    def test_each_change_is_a_numbered_card(self):
        parameters = json.dumps(
            {
                "changes": [
                    {
                        "tool_name": "notion__API-post-page",
                        "purpose": "Create the Odysseus page",
                        "arguments": {"parent": {"page_id": "p1"}, "title": "Odysseus"},
                    },
                    {"tool_name": "notion__API-patch-page", "arguments": {"page_id": "p2"}},
                ]
            }
        )
        request = ConsentRequest(
            request_id="0", tool_name="submit_change_set", parameters=parameters
        )

        text = _render(ui.consent_panel([request]))

        assert "approval needed · 2 changes" in text
        assert "1. API-post-page  notion" in text
        assert "Create the Odysseus page" in text
        assert "2. API-patch-page" in text
        assert "Nothing has been written yet." in text

    @pytest.mark.unit
    def test_another_tool_still_shows_its_parameters(self):
        request = ConsentRequest(
            request_id="0", tool_name="post_item", parameters='{"name": "chair"}'
        )

        text = _render(ui.consent_panel([request]))

        assert "1. post_item" in text
        assert "chair" in text

"""Stream projection: what the user sees while the agent works."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from tool_fixtures import mcp_tool

from deep_agents_sdk.integrations.deepagents import stream as stream_module
from deep_agents_sdk.integrations.deepagents.middleware import UsageLedger
from deep_agents_sdk.integrations.deepagents.stream import stream_events
from deep_agents_sdk.models import StreamChunk, StreamComplete, StreamThought

SUB = ("tools:abc",)


def _spec(name: str, display: str):
    return mcp_tool(name, "read", title=display)


async def _events(items: list, specs: list | None = None) -> list:
    async def source():
        for item in items:
            yield item

    return [e async for e in stream_events(source(), tools=specs or [], usage=UsageLedger())]


def _call(name: str, call_id: str, **args: object) -> dict:
    return {
        "model": {
            "messages": [
                AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])
            ]
        }
    }


def _result(name: str, call_id: str, status: str = "success") -> dict:
    return {
        "tools": {"messages": [ToolMessage("ok", tool_call_id=call_id, name=name, status=status)]}
    }


class TestAnswerText:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_only_the_coordinators_text_becomes_the_answer(self):
        events = await _events(
            [
                ((), "messages", (AIMessageChunk(content="回答"), {})),
                (
                    SUB,
                    "messages",
                    (AIMessageChunk(content='{"evidence": []}'), {"lc_agent_name": "investigator"}),
                ),
            ]
        )

        chunks = [e for e in events if isinstance(e, StreamChunk)]
        assert [c.text for c in chunks] == ["回答"]
        assert events[-1] == StreamComplete(text="回答", usage=events[-1].usage, tool_calls=0)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_items_without_a_namespace_still_work(self):
        events = await _events([("messages", (AIMessageChunk(content="hi"), {}))])
        assert [e.text for e in events if isinstance(e, StreamChunk)] == ["hi"]


class TestToolProgress:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_delegation_shows_as_started_then_succeeded(self):
        events = await _events(
            [
                ((), "updates", _call("task", "t1", subagent_type="investigator", description="q")),
                ((), "updates", _result("task", "t1")),
            ]
        )

        thoughts = [(e.status, e.display_name) for e in events if isinstance(e, StreamThought)]
        assert thoughts == [
            ("started", "情報を調べています"),
            ("succeeded", "情報を調べています"),
        ]
        assert events[-1].tool_calls == 1

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_ask_user_shows_as_a_pick_list_pause(self):
        events = await _events(
            [
                ((), "updates", _call("ask_user", "c1", question="Which?", options=["A", "B"])),
            ]
        )

        thoughts = [(e.status, e.display_name) for e in events if isinstance(e, StreamThought)]
        assert thoughts == [("started", "選択を待っています")]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_subagents_mcp_reads_are_shown_by_display_name(self):
        spec = _spec("listWarehouses", "倉庫一覧の取得")
        events = await _events(
            [
                (SUB, "updates", _call(spec.name, "r1")),
                (SUB, "updates", _result(spec.name, "r1")),
            ],
            specs=[spec],
        )

        thoughts = [(e.status, e.display_name) for e in events if isinstance(e, StreamThought)]
        assert thoughts[0][0] == "started"
        assert thoughts[1][0] == "succeeded"
        assert thoughts[0][1] == thoughts[1][1]
        # Subagent tool calls are shown, not counted as the coordinator's.
        assert events[-1].tool_calls == 0

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_structured_output_helpers_stay_off_the_wire(self):
        events = await _events(
            [
                (SUB, "updates", _call("InvestigationEvidence", "s1")),
                (SUB, "updates", _result("InvestigationEvidence", "s1")),
            ]
        )
        assert [e for e in events if isinstance(e, StreamThought)] == []

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_harness_progress_is_streamed(self):
        events = await _events([((), "custom", {"progress": "登録しています 6/28件"})])
        (thought,) = [e for e in events if isinstance(e, StreamThought)]
        assert thought.display_name == "登録しています 6/28件"


class TestStepStructure:
    """Each step says what it is and which agent ran it, for the REPL's timeline."""

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_subagent_and_its_tool_calls_are_tagged(self):
        search = _spec("API-post-search", "Post Search")
        events = await _events(
            [
                ((), "updates", _call("task", "t1", subagent_type="investigator")),
                (SUB, "messages", (AIMessageChunk(content=""), {"lc_agent_name": "investigator"})),
                (SUB, "updates", _call(search.name, "c1")),
                (SUB, "updates", _result(search.name, "c1", status="error")),
                ((), "updates", _result("task", "t1")),
            ],
            specs=[search],
        )

        thoughts = [e for e in events if isinstance(e, StreamThought)]
        delegation, call, failure, done = thoughts
        assert (delegation.step, delegation.subagent, delegation.agent) == (
            "subagent",
            "investigator",
            None,
        )
        assert (call.step, call.agent, call.call_id) == ("tool", "investigator", "c1")
        assert (failure.status, failure.call_id, failure.display_name) == (
            "failed",
            "c1",
            "Post Search",
        )
        assert (done.status, done.subagent) == ("succeeded", "investigator")

    @pytest.mark.unit
    def test_the_wire_form_carries_the_label_not_the_tool_name(self):
        thought = StreamThought(
            tool_name="notion__API-post-search",
            display_name="Post Search",
            call_id="c1",
            agent="investigator",
        )

        data = thought.to_part_data()

        assert data["label"] == "Post Search"
        assert "notion__API-post-search" not in str(data)


class TestMutatorProgress:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_drafted_changes_are_counted_and_throttled(self, monkeypatch):
        clock = iter([0.0, 1.0, 5.0, 6.0, 20.0])
        monkeypatch.setattr(stream_module, "monotonic", lambda: next(clock))
        drafted = '{"tool_name": "inventory__postOrders"},'
        meta = {"lc_agent_name": "mutator"}
        items = [
            (SUB, "messages", (AIMessageChunk(content=drafted * 5), meta)),  # 5 at t=0 → shown
            (SUB, "messages", (AIMessageChunk(content=drafted * 5), meta)),  # 10 at t=1 → too soon
            (SUB, "messages", (AIMessageChunk(content=drafted), meta)),  # 11 at t=5 → shown
            (SUB, "messages", (AIMessageChunk(content=drafted), meta)),  # 12 at t=6 → below step
            (SUB, "messages", (AIMessageChunk(content=drafted * 4), meta)),  # 16 at t=20 → shown
        ]

        events = await _events(items)

        labels = [e.display_name for e in events if isinstance(e, StreamThought)]
        assert labels == ["変更案 5件 作成済み", "変更案 11件 作成済み", "変更案 16件 作成済み"]
        assert [e for e in events if isinstance(e, StreamChunk)] == []

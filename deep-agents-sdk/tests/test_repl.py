"""The chat REPL against a real A2A server stack with a scripted executor."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from a2a.utils import TransportProtocol
from google.protobuf.json_format import ParseDict
from google.protobuf.struct_pb2 import Value
from rich.console import Console
from starlette.applications import Starlette

from deep_agents_sdk.core.consent_bridge import (
    choice_responses_from_context,
    consent_responses_from_context,
)
from deep_agents_sdk.models import ChoiceOption, ChoiceRequest, ConsentRequest, StreamThought
from deep_agents_sdk.models.chart import ChartPoint, ChartSeries, ChartSpec
from deep_agents_sdk.repl import attachments, sessions, ui
from deep_agents_sdk.repl import chat as chat_module
from deep_agents_sdk.repl.agents import AgentTarget, discover_agents, parse_target
from deep_agents_sdk.repl.chat import ChatRepl

BASE = "http://agent"

pytestmark = pytest.mark.unit


def _value(payload: dict) -> Value:
    value = Value()
    ParseDict(payload, value)
    return value


_WORK = [
    StreamThought(
        tool_name="task",
        display_name="Gathering facts",
        call_id="t1",
        step="subagent",
        subagent="investigator",
    ),
    StreamThought(
        tool_name="notion__API-post-search",
        display_name="Post Search",
        call_id="c1",
        agent="investigator",
    ),
    StreamThought(
        tool_name="notion__API-post-search",
        display_name="Post Search",
        status="succeeded",
        call_id="c1",
        agent="investigator",
    ),
    StreamThought(
        tool_name="task",
        display_name="Gathering facts",
        status="succeeded",
        call_id="t1",
        step="subagent",
        subagent="investigator",
    ),
]


class ScriptedExecutor(AgentExecutor):
    """``approve`` pauses for consent, ``pick`` for a choice, anything else echoes."""

    def __init__(self) -> None:
        self.contexts: list[str] = []
        self.resumed_task_ids: list[str] = []
        self.files: list[tuple[str, str, bytes]] = []
        self.texts: list[str] = []

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = Task(
                id=context.task_id,
                context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
            )
            await event_queue.enqueue_event(task)
        else:
            self.resumed_task_ids.append(task.id)
        self.contexts.append(task.context_id)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()

        consents = consent_responses_from_context(context)
        choices = choice_responses_from_context(context)
        text = context.get_user_input()
        self.texts.append(text)
        message_parts = context.message.parts if context.message is not None else []
        self.files.extend(
            (part.filename, part.media_type, bytes(part.raw))
            for part in message_parts
            if part.HasField("raw")
        )
        if consents:
            verdict = "approved" if all(c.granted for c in consents) else "rejected"
            await updater.add_artifact([Part(text=f"change {verdict}")], name="answer")
            await updater.complete()
            return
        if choices:
            await updater.add_artifact([Part(text=f"picked {choices[0].selected}")], name="answer")
            await updater.complete()
            return
        if text == "approve":
            request = ConsentRequest(request_id="0", tool_name="post_item", parameters="{}")
            await updater.update_status(
                TaskState.TASK_STATE_INPUT_REQUIRED,
                updater.new_agent_message([Part(data=_value(request.to_part_data()))]),
            )
            return
        if text == "pick":
            request = ChoiceRequest(
                request_id="q1",
                question="Which month?",
                options=[
                    ChoiceOption(id="apr", label="April"),
                    ChoiceOption(id="may", label="May"),
                ],
            )
            await updater.update_status(
                TaskState.TASK_STATE_INPUT_REQUIRED,
                updater.new_agent_message([Part(data=_value(request.to_part_data()))]),
            )
            return
        if text == "fail":
            await updater.failed(updater.new_agent_message([Part(text="it broke")]))
            return
        if text == "work":
            for thought in _WORK:
                await updater.update_status(
                    TaskState.TASK_STATE_WORKING,
                    updater.new_agent_message(
                        [
                            Part(text=f"{thought.status}: {thought.display_name}"),
                            Part(data=_value(thought.to_part_data())),
                        ]
                    ),
                )
            await updater.add_artifact([Part(text="done working")], artifact_id="a1", name="answer")
            await updater.complete()
            return
        await updater.update_status(
            TaskState.TASK_STATE_WORKING, updater.new_agent_message([Part(text="running: echo")])
        )
        chart = ChartSpec(
            title="sales", series=[ChartSeries(name="s", points=[ChartPoint(x="a", y=1)])]
        )
        await updater.add_artifact([Part(data=_value(chart.to_part_data()))], name="chart")
        await updater.add_artifact([Part(text="echo: ")], artifact_id="a1", name="answer")
        await updater.add_artifact([Part(text=text)], artifact_id="a1", name="answer", append=True)
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError


def _app(executor: AgentExecutor) -> Starlette:
    card = AgentCard(
        name="scripted",
        description="test agent",
        version="1.0",
        supported_interfaces=[
            AgentInterface(
                url=f"{BASE}/",
                protocol_binding=TransportProtocol.JSONRPC.value,
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(streaming=True),
    )
    handler = DefaultRequestHandler(
        agent_executor=executor, task_store=InMemoryTaskStore(), agent_card=card
    )
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])


@pytest.fixture
def chat_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(sessions.CHAT_DIR_ENV, str(tmp_path / "chat"))
    return tmp_path / "chat"


@pytest.fixture
def executor() -> ScriptedExecutor:
    return ScriptedExecutor()


@pytest.fixture
async def repl(executor: ScriptedExecutor, chat_dir: Path):
    transport = httpx.ASGITransport(app=_app(executor))
    async with httpx.AsyncClient(transport=transport, base_url=BASE) as http:
        console = Console(file=io.StringIO(), width=120, force_terminal=False)
        target = AgentTarget("scripted", BASE, source="test")
        instance = ChatRepl([target], http=http, console=console)
        assert await instance.connect(target)
        yield instance


def _output(repl: ChatRepl) -> str:
    return repl.console.file.getvalue()  # type: ignore[attr-defined]


class TestTurns:
    async def test_streams_answer_chart_and_saves_session(self, repl, chat_dir):
        await repl.send("hello")

        out = _output(repl)
        assert "echo: hello" in out
        assert "chart" in out and "sales" in out
        saved = sessions.load(repl.session.id)
        assert saved is not None
        assert saved.messages == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "echo: hello"},
        ]

    async def test_turns_share_one_context(self, repl, executor):
        await repl.send("one")
        await repl.send("two")

        assert executor.contexts == [repl.session.id, repl.session.id]

    async def test_failure_is_shown_not_recorded_as_answer(self, repl):
        await repl.send("fail")

        assert "it broke" in _output(repl)
        assert repl.session.messages == [{"role": "user", "content": "fail"}]


class TestActivity:
    async def test_structured_steps_fold_into_a_summary(self, repl):
        await repl.send("work")

        out = _output(repl)
        assert "done working" in out
        assert "✓ done" in out
        assert "2 steps" in out
        assert "investigator" in out
        # Tool names never reach the client, only labels.
        assert "notion__API-post-search" not in out


class TestDroppedFiles:
    async def test_a_dropped_path_is_sent_as_the_file(self, repl, executor, tmp_path):
        report = tmp_path / "Q3 report.csv"
        report.write_text("month,sales\napr,10\n")

        await repl.send(f"'{report}' summarize this")

        assert executor.texts[-1] == "summarize this"
        assert executor.files == [("Q3 report.csv", "text/csv", b"month,sales\napr,10\n")]
        assert "Q3 report.csv" in _output(repl)
        saved = sessions.load(repl.session.id)
        assert saved is not None
        assert saved.messages[0]["content"] == "summarize this\n[attached: Q3 report.csv]"

    async def test_a_file_alone_still_sends_a_message(self, repl, executor, tmp_path):
        note = tmp_path / "note.txt"
        note.write_text("hi")

        await repl.send(str(note))

        assert executor.texts[-1] == "Attached: note.txt"
        assert [name for name, _, _ in executor.files] == ["note.txt"]

    async def test_an_oversized_file_is_not_sent(self, repl, executor, tmp_path, monkeypatch):
        monkeypatch.setattr(attachments, "MAX_FILE_BYTES", 4)
        big = tmp_path / "big.txt"
        big.write_text("too many bytes")

        await repl.send(f"{big} read it")

        assert executor.files == []
        assert executor.texts[-1] == "read it"
        assert "over the 32 MB limit" in _output(repl)


class TestPendingInput:
    async def test_consent_resumes_the_paused_task(self, repl, executor, monkeypatch):
        await repl.send("approve")
        assert repl.pending is not None
        assert repl.pending.consents[0].tool_name == "post_item"
        paused_task = repl.pending.task_id

        async def approve() -> bool:
            return True

        monkeypatch.setattr(ui, "ask_consent", approve)
        await repl.answer_pending()

        assert repl.pending is None
        assert "change approved" in _output(repl)
        assert executor.resumed_task_ids == [paused_task]

    async def test_rejection_is_sent(self, repl, monkeypatch):
        await repl.send("approve")

        async def reject() -> bool:
            return False

        monkeypatch.setattr(ui, "ask_consent", reject)
        await repl.answer_pending()

        assert "change rejected" in _output(repl)

    async def test_decide_later_keeps_the_pause(self, repl, monkeypatch):
        await repl.send("approve")

        async def later() -> None:
            return None

        monkeypatch.setattr(ui, "ask_consent", later)
        await repl.answer_pending()

        assert repl.pending is not None
        assert repl.decide_later

    async def test_choice_sends_option_ids(self, repl, monkeypatch):
        await repl.send("pick")
        assert repl.pending is not None and repl.pending.choices

        async def pick(requests):
            return {requests[0].request_id: ["may"]}

        monkeypatch.setattr(ui, "ask_choices", pick)
        await repl.answer_pending()

        assert "picked ['may']" in _output(repl)


class TestCommands:
    async def test_new_starts_a_fresh_context(self, repl):
        first = repl.session.id
        await chat_module.cmd_new(repl, "")
        assert repl.session.id != first

    async def test_resume_reloads_transcript(self, repl):
        await repl.send("hello")
        saved_id = repl.session.id
        await chat_module.cmd_new(repl, "")

        await chat_module.cmd_resume(repl, saved_id[:8])

        assert repl.session.id == saved_id
        assert len(repl.session.messages) == 2

    async def test_export_writes_markdown(self, repl, tmp_path):
        await repl.send("hello")
        path = tmp_path / "out.md"

        await chat_module.cmd_export(repl, str(path))

        assert "echo: hello" in path.read_text(encoding="utf-8")

    async def test_unreachable_agent_keeps_the_current_one(self, repl):
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        current, session = repl.target, repl.session
        async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as down:
            repl.http = down
            ok = await repl.connect(AgentTarget("gone", "http://nowhere.invalid", source="test"))
        assert not ok
        assert (repl.target, repl.session) == (current, session)
        assert "Could not reach" in _output(repl)

    async def test_agent_by_url_is_added(self, repl):
        target = repl.resolve_target("other=http://other:9000")
        assert target == AgentTarget("other", "http://other:9000", source="/agent")
        assert target in repl.agents


class TestDiscovery:
    def test_parse_target_forms(self):
        assert parse_target("http://h:1/", source="x").url == "http://h:1"
        assert parse_target("acc=http://h:1", source="x").name == "acc"
        with pytest.raises(ValueError, match="http"):
            parse_target("h:1", source="x")

    def test_reads_workspace_configs_and_env(self, tmp_path, monkeypatch):
        (tmp_path / "pyproject.toml").write_text("[tool.uv.workspace]\nmembers=[]\n")
        app = tmp_path / "agents" / "box" / "config" / "app"
        app.mkdir(parents=True)
        (app / "box-agent.local.yaml").write_text(
            "name: box-agent\nserver:\n  port: 8103\n  public_url: 'http://localhost:8103'\n"
        )
        monkeypatch.setenv(
            "DEEP_AGENTS_URLS", "remote=https://remote.example, http://localhost:8103"
        )

        found = discover_agents(["first=http://first:1"], cwd=tmp_path / "agents")

        assert [(a.name, a.url) for a in found] == [
            ("first", "http://first:1"),
            ("remote", "https://remote.example"),
            ("localhost:8103", "http://localhost:8103"),
        ]


class TestPicks:
    request = ChoiceRequest(
        request_id="q",
        question="?",
        options=[ChoiceOption(id="a", label="A"), ChoiceOption(id="b", label="B")],
    )

    def test_single(self):
        assert ui.parse_picks("2", self.request) == ["b"]

    def test_multiple_needs_allow_multiple(self):
        assert ui.parse_picks("1,2", self.request) is None
        multi = self.request.model_copy(update={"allow_multiple": True})
        assert ui.parse_picks("1, 2", multi) == ["a", "b"]

    def test_out_of_range(self):
        assert ui.parse_picks("3", self.request) is None


def test_session_file_is_plain_json(chat_dir):
    session = sessions.ChatSession.new(agent_url=BASE, agent_name="scripted")
    session.append("user", "hi")
    sessions.save(session)

    raw = json.loads((chat_dir / "sessions" / f"{session.id}.json").read_text())
    assert raw["agent_url"] == BASE
    assert sessions.last_session_id() == session.id

"""Interactive user <-> agent chat over A2A, against any agent picked at runtime."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from a2a.client import Client, ClientConfig, ClientFactory
from a2a.types import AgentCard, SendMessageRequest, TaskState
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.shortcuts.prompt import CompleteStyle
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from deep_agents_sdk.models import ChoiceRequest, ConsentRequest
from deep_agents_sdk.repl import attachments, sessions, ui
from deep_agents_sdk.repl.agents import AgentTarget, fetch_card, parse_target
from deep_agents_sdk.repl.wire import (
    ChartReceived,
    Progress,
    StepUpdate,
    TaskStarted,
    TextChunk,
    TurnEnded,
    choice_reply_parts,
    consent_reply_parts,
    project,
    state_label,
    user_message,
)

_TIMEOUT = httpx.Timeout(300.0, connect=5.0)
_PROBE_TIMEOUT = 2.0


def _outcome(end: TurnEnded) -> str:
    """How a finished turn reads in the timeline's summary line."""
    if end.state == TaskState.TASK_STATE_INPUT_REQUIRED:
        return "paused"
    if end.state in (TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED):
        return "failed"
    return "done"


class _TurnAborted(Exception):
    """The user pressed Esc or Ctrl-C while a turn was streaming."""


@dataclass
class _Pending:
    """An input-required pause the next message must answer."""

    task_id: str
    consents: list[ConsentRequest]
    choices: list[ChoiceRequest]


type Handler = Callable[["ChatRepl", str], Awaitable[None]]


@dataclass(frozen=True)
class _Command:
    name: str
    handler: Handler
    help: str
    usage: str = ""


class _History(InMemoryHistory):
    """Up-arrow history of messages only, never slash commands."""

    def append_string(self, string: str) -> None:
        """Skip slash commands."""
        if not string.lstrip().startswith("/"):
            super().append_string(string)


class _SlashCompleter(Completer):
    """Complete command names after ``/``."""

    def __init__(self, repl: ChatRepl) -> None:
        self._repl = repl

    def get_completions(self, document: Document, complete_event: Any) -> Iterable[Completion]:
        """Yield matching commands."""
        del complete_event
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text:
            return
        for command in self._repl.commands.values():
            if command.name.startswith(text[1:]):
                yield Completion(
                    f"/{command.name}",
                    start_position=-len(text),
                    display_meta=command.help,
                )


class ChatRepl:  # pylint: disable=too-many-instance-attributes
    """One terminal session: an active agent, its conversation, and slash commands."""

    def __init__(
        self,
        agents: list[AgentTarget],
        *,
        http: httpx.AsyncClient,
        console: Console | None = None,
    ) -> None:
        """Bind the known agents and the HTTP client every call shares."""
        self.agents = agents
        self.http = http
        self.console = console or Console(highlight=False)
        self.commands: dict[str, _Command] = {c.name: c for c in _COMMANDS}
        self.target: AgentTarget | None = None
        self.card: AgentCard | None = None
        self.client: Client | None = None
        self.session: sessions.ChatSession | None = None
        self.pending: _Pending | None = None
        self.decide_later = False
        self.should_exit = False
        kb = KeyBindings()
        ui.add_idle_ctrl_c(kb)
        self._prompt: PromptSession[str] = PromptSession(
            history=_History(),
            completer=_SlashCompleter(self),
            complete_while_typing=True,
            complete_style=CompleteStyle.COLUMN,
            key_bindings=kb,
            style=ui.INPUT_STYLE,
            placeholder=ui.INPUT_PLACEHOLDER,
            bottom_toolbar=ui.bottom_toolbar("input"),
            erase_when_done=True,
        )

    # ---- agent ---------------------------------------------------------------

    @property
    def agent_title(self) -> str:
        """Display name of the active agent."""
        if self.card is not None and self.card.name:
            return self.card.name
        return self.target.name if self.target else "no agent"

    async def connect(self, target: AgentTarget, *, new_session: bool = True) -> bool:
        """Make *target* the active agent. On failure the previous one stays."""
        try:
            card = await fetch_card(self.http, target.url)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.console.print(
                ui.error_panel(f"Could not reach {target.url}.\nIs it running?\n\n{exc}", "agent")
            )
            return False
        self.target, self.card = target, card
        self.client = ClientFactory(ClientConfig(httpx_client=self.http)).create(card)
        self.pending, self.decide_later = None, False
        if new_session or self.session is None:
            self.session = sessions.ChatSession.new(agent_url=target.url, agent_name=card.name)
        self.console.print(self._card_panel())
        return True

    def _card_panel(self) -> Panel:
        card = self.card
        assert card is not None and self.target is not None
        body = Text()
        body.append(f"{card.name}", style="bold")
        body.append(f"  v{card.version}\n" if card.version else "\n", style="dim")
        body.append(f"{self.target.url}\n", style="cyan")
        if card.description:
            body.append(f"{card.description}\n")
        for skill in card.skills:
            body.append(f"  • {skill.name or skill.id}", style="green")
            if skill.description:
                body.append(f" — {skill.description}", style="dim")
            body.append("\n")
        if self.session is not None:
            body.append(f"session {self.session.id}", style="dim")
        return Panel(body, title="agent", title_align="left", border_style="blue")

    def resolve_target(self, query: str) -> AgentTarget | None:
        """Find an agent by list number, name, or URL."""
        query = query.strip()
        if query.isdigit() and 1 <= int(query) <= len(self.agents):
            return self.agents[int(query) - 1]
        for target in self.agents:
            if query in (target.name, target.url):
                return target
        if query.startswith(("http://", "https://")) or "=" in query:
            target = parse_target(query, source="/agent")
            self.agents.append(target)
            return target
        return None

    # ---- turns ---------------------------------------------------------------

    async def send(self, text: str) -> None:
        """Send a new user message."""
        if self.client is None or self.session is None:
            self.console.print("[yellow]No agent connected. Use /agents or /agent <url>.[/yellow]")
            return
        message, dropped = attachments.find_dropped_files(text)
        files = [file for file in dropped if not file.too_large]
        for file in dropped:
            if file.too_large:
                self.console.print(
                    f"[yellow]Not sent: {file.label()} is over the 32 MB limit.[/yellow]"
                )
        if not message and not files:
            return
        if not message:
            message = "Attached: " + ", ".join(file.path.name for file in files)
        self.console.print(ui.user_panel(message, files=[file.label() for file in files]))
        names = "".join(f"\n[attached: {file.path.name}]" for file in files)
        self.session.append("user", message + names)
        parts = [attachments.file_part(file) for file in files]
        await self._turn(user_message(message, context_id=self.session.id, extra_parts=parts))

    async def answer_pending(self) -> None:
        """Ask the user about the pending pause and send the answer."""
        pending = self.pending
        if pending is None or self.session is None:
            return
        if pending.consents:
            self.console.print(ui.consent_panel(pending.consents))
            granted = await ui.ask_consent()
            if granted is None:
                self._defer()
                return
            label = "approved" if granted else "rejected"
            parts = consent_reply_parts(pending.consents, granted=granted)
        else:
            self.console.print(ui.choice_panel(pending.choices))
            answers = await ui.ask_choices(pending.choices)
            if answers is None:
                self._defer()
                return
            label = ", ".join(
                option.label
                for request in pending.choices
                for option in request.options
                if option.id in answers.get(request.request_id, [])
            )
            parts = choice_reply_parts(answers)
        self.console.print(ui.user_panel(label))
        self.session.append("user", f"[{label}]")
        self.pending, self.decide_later = None, False
        message = user_message(
            "", context_id=self.session.id, task_id=pending.task_id, extra_parts=parts
        )
        await self._turn(message, on_abort=pending)

    def _defer(self) -> None:
        self.decide_later = True
        self.console.print("[dim]Decision pending. Type /decide when ready.[/dim]")

    async def _turn(self, message: Any, *, on_abort: _Pending | None = None) -> None:
        """Stream one turn, with Esc/Ctrl-C to abort it client-side."""
        assert self.client is not None and self.session is not None
        request = SendMessageRequest(message=message)
        view = ui.TurnView(self.console, self.agent_title)
        ended: list[TurnEnded] = []

        async def consume() -> None:
            view.start()
            assert self.client is not None
            async for response in self.client.send_message(request):
                for event in project(response):
                    match event:
                        case TextChunk(text=text):
                            view.append(text)
                        case StepUpdate():
                            view.step(event)
                        case Progress(text=text):
                            view.note(text)
                        case ChartReceived(chart=chart):
                            self.console.print(ui.chart_panel(chart))
                        case TurnEnded():
                            ended.append(event)
                        case TaskStarted():
                            pass
                if ended:
                    return

        abort = asyncio.Event()
        watcher = asyncio.create_task(ui.wait_for_abort(abort))
        stream = asyncio.create_task(consume())
        outcome = "done"
        try:
            with ui.ignore_sigint():
                await asyncio.wait({stream, watcher}, return_when=asyncio.FIRST_COMPLETED)
                if abort.is_set() and not stream.done():
                    stream.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stream
                    raise _TurnAborted
                abort.set()
                await watcher
                await stream
        except _TurnAborted:
            outcome = "aborted"
            view.stop(outcome)
            self.pending = on_abort
            self.console.print(
                ui.error_panel("Turn aborted. The agent may still finish it.", "aborted")
            )
            return
        except Exception as exc:  # pylint: disable=broad-exception-caught
            outcome = "failed"
            view.stop(outcome)
            self.pending = on_abort
            self.console.print(ui.error_panel(f"{type(exc).__name__}: {exc}", "transport error"))
            return
        finally:
            if outcome == "done":
                outcome = _outcome(ended[-1]) if ended else "done"
            answer = view.stop(outcome)

        if answer:
            self.session.append("assistant", answer)
        if ended:
            self._finish(ended[-1], answered=bool(answer))
        sessions.save(self.session)

    def _finish(self, end: TurnEnded, *, answered: bool) -> None:
        if end.state == TaskState.TASK_STATE_INPUT_REQUIRED and (end.consents or end.choices):
            self.pending = _Pending(task_id=end.task_id, consents=end.consents, choices=end.choices)
            self.decide_later = False
            return
        if end.text and not answered:
            assert self.session is not None
            failed = end.state in (TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED)
            if failed:
                self.console.print(ui.error_panel(end.text, state_label(end.state)))
            else:
                self.console.print(ui.agent_panel(end.text, self.agent_title))
                self.session.append("assistant", end.text)
            return
        if end.state != TaskState.TASK_STATE_COMPLETED:
            self.console.print(f"[dim]turn ended: {state_label(end.state)}[/dim]")

    # ---- loop ----------------------------------------------------------------

    async def start(self, initial: AgentTarget | None, *, resume: str | None = None) -> None:
        """Connect to the first agent, or resume a saved session."""
        self.console.print(
            Panel(
                Text.from_markup(
                    "[bold]Deep Agents · chat[/bold]\n"
                    "[dim]/agents to list · /agent <n|name|url> to switch · /help for more\n"
                    "Esc/Ctrl-C aborts a running turn · sessions in "
                    f"{sessions.chat_dir()}[/dim]"
                ),
                border_style="blue",
            )
        )
        if resume is not None:
            await cmd_resume(self, resume)
            if self.client is not None:
                return
        if initial is not None:
            await self.connect(initial)
        elif not self.agents:
            self.console.print("[yellow]No agents found. Use /agent <url> to connect.[/yellow]")

    async def loop(self) -> int:
        """Read input until /quit or Ctrl-D."""
        while not self.should_exit:
            if self.pending is not None and not self.decide_later:
                await self.answer_pending()
                continue
            try:
                with patch_stdout(raw=True):
                    line = await self._prompt.prompt_async(
                        ui.prompt_message(self.agent_title, pending=self.pending is not None)
                    )
            except (EOFError, KeyboardInterrupt):
                break
            text = line.strip()
            if not text:
                continue
            if text.startswith("/") and not attachments.starts_with_file(text):
                name, _, args = text[1:].partition(" ")
                command = self.commands.get(name.lower())
                if command is None:
                    self.console.print(f"[dim]Unknown command /{name}. Try /help.[/dim]")
                    continue
                await command.handler(self, args.strip())
                continue
            if self.pending is not None:
                self.console.print("[yellow]Answer the pending decision first.[/yellow]")
                self.decide_later = False
                continue
            await self.send(text)
        return 0


# ---- slash commands ----------------------------------------------------------


async def cmd_help(repl: ChatRepl, _args: str) -> None:
    """List commands."""
    table = Table(box=None, show_header=False)
    for command in repl.commands.values():
        table.add_row(f"[cyan]/{command.name}[/cyan] {command.usage}", command.help)
    table.add_row("", "")
    table.add_row("[cyan]drag a file[/cyan]", "drop it on the prompt to attach it to your message")
    repl.console.print(Panel(table, title="commands", title_align="left", border_style="dim"))


async def cmd_quit(repl: ChatRepl, _args: str) -> None:
    """Leave the REPL."""
    repl.should_exit = True


async def _probe(repl: ChatRepl, target: AgentTarget) -> str:
    try:
        card = await asyncio.wait_for(fetch_card(repl.http, target.url), _PROBE_TIMEOUT)
    except Exception:  # pylint: disable=broad-exception-caught
        return "[red]down[/red]"
    return f"[green]up[/green] {card.name} v{card.version}"


async def cmd_agents(repl: ChatRepl, _args: str) -> None:
    """List known agents and whether each is reachable."""
    if not repl.agents:
        repl.console.print("[dim]No agents known. /agent <url> adds one.[/dim]")
        return
    statuses = await asyncio.gather(*(_probe(repl, target) for target in repl.agents))
    table = Table(box=None)
    for column in ("#", "name", "url", "status", "from"):
        table.add_column(column, style="dim" if column in ("#", "from") else "")
    for number, (target, status) in enumerate(zip(repl.agents, statuses, strict=True), start=1):
        marker = "▶ " if repl.target and target.url == repl.target.url else ""
        table.add_row(str(number), f"{marker}{target.name}", target.url, status, target.source)
    repl.console.print(Panel(table, title="agents", title_align="left", border_style="dim"))


async def cmd_agent(repl: ChatRepl, args: str) -> None:
    """Show the active agent, or switch to another one."""
    if not args:
        if repl.card is None:
            repl.console.print("[dim]No agent connected.[/dim]")
        else:
            repl.console.print(repl._card_panel())  # pylint: disable=protected-access
        return
    try:
        target = repl.resolve_target(args)
    except ValueError as exc:
        repl.console.print(f"[red]{exc}[/red]")
        return
    if target is None:
        repl.console.print(f"[red]No agent {args!r}. See /agents.[/red]")
        return
    await repl.connect(target)


async def cmd_new(repl: ChatRepl, _args: str) -> None:
    """Start a fresh conversation with the active agent."""
    if repl.target is None or repl.card is None:
        repl.console.print("[dim]No agent connected.[/dim]")
        return
    repl.session = sessions.ChatSession.new(agent_url=repl.target.url, agent_name=repl.card.name)
    repl.pending, repl.decide_later = None, False
    repl.console.print(f"[dim]new session {repl.session.id}[/dim]")


async def cmd_sessions(repl: ChatRepl, _args: str) -> None:
    """List saved sessions."""
    saved = sessions.list_sessions()
    if not saved:
        repl.console.print("[dim]No saved sessions.[/dim]")
        return
    table = Table(box=None)
    for column in ("id", "agent", "updated", "turns", "first message"):
        table.add_column(column)
    for item in saved[:30]:
        table.add_row(
            item.id[:8],
            item.agent_name,
            item.updated_at.replace("T", " ")[:16],
            str(len(item.messages)),
            item.preview,
        )
    repl.console.print(Panel(table, title="sessions", title_align="left", border_style="dim"))


async def cmd_resume(repl: ChatRepl, args: str) -> None:
    """Resume a saved session (latest when no id is given)."""
    query = args or sessions.last_session_id() or ""
    found = sessions.resolve(query) if query else None
    if found is None:
        repl.console.print(f"[red]No session matches {query!r}. See /sessions.[/red]")
        return
    target = next((t for t in repl.agents if t.url == found.agent_url), None)
    target = target or AgentTarget(found.agent_name, found.agent_url, source="session")
    if target not in repl.agents:
        repl.agents.append(target)
    repl.session = found
    if not await repl.connect(target, new_session=False):
        return
    await cmd_history(repl, "")


async def cmd_history(repl: ChatRepl, _args: str) -> None:
    """Replay this session's transcript."""
    if repl.session is None or not repl.session.messages:
        repl.console.print("[dim]Nothing yet.[/dim]")
        return
    for message in repl.session.messages:
        content = message.get("content", "")
        if message.get("role") == "user":
            repl.console.print(ui.user_panel(content))
        else:
            repl.console.print(ui.agent_panel(content, repl.session.agent_name))


async def cmd_export(repl: ChatRepl, args: str) -> None:
    """Write the transcript as Markdown."""
    if repl.session is None or not repl.session.messages:
        repl.console.print("[dim]Nothing to export.[/dim]")
        return
    target = Path(args) if args else sessions.chat_dir() / f"{repl.session.id}.md"
    path = await asyncio.to_thread(_write_text, target, repl.session.to_markdown())
    repl.console.print(f"[dim]wrote[/dim] {path}")


def _write_text(path: Path, text: str) -> Path:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


async def cmd_decide(repl: ChatRepl, _args: str) -> None:
    """Answer the pending approval or question."""
    if repl.pending is None:
        repl.console.print("[dim]Nothing pending.[/dim]")
        return
    repl.decide_later = False


async def cmd_clear(repl: ChatRepl, _args: str) -> None:
    """Clear the screen (the session is kept)."""
    repl.console.clear()


_COMMANDS = [
    _Command("help", cmd_help, "list commands"),
    _Command("agents", cmd_agents, "list known agents and their status"),
    _Command("agent", cmd_agent, "show or switch the active agent", "[n|name|url]"),
    _Command("new", cmd_new, "start a new conversation"),
    _Command("sessions", cmd_sessions, "list saved sessions"),
    _Command("resume", cmd_resume, "resume a saved session", "[id]"),
    _Command("history", cmd_history, "replay this conversation"),
    _Command("export", cmd_export, "write the conversation as Markdown", "[path]"),
    _Command("decide", cmd_decide, "answer the pending approval or question"),
    _Command("clear", cmd_clear, "clear the screen"),
    _Command("quit", cmd_quit, "leave"),
    _Command("exit", cmd_quit, "leave"),
]


async def run_chat(
    agents: list[AgentTarget],
    *,
    initial: AgentTarget | None = None,
    resume: str | None = None,
) -> int:
    """Open the REPL."""
    async with httpx.AsyncClient(timeout=_TIMEOUT) as http:
        repl = ChatRepl(agents, http=http)
        await repl.start(initial or (agents[0] if agents else None), resume=resume)
        return await repl.loop()

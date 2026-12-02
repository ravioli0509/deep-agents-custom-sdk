"""Terminal pieces for the chat REPL (prompt_toolkit input, Rich output).

Ported from the ai-cowork-agent-toolkit chat REPL, minus its platform panels.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import sys
import textwrap
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML, FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style
from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from deep_agents_sdk.models import ChoiceRequest, ConsentRequest
from deep_agents_sdk.models.chart import ChartSpec
from deep_agents_sdk.repl.wire import StepUpdate

INPUT_STYLE = Style.from_dict(
    {
        "frame.border": "ansiblue",
        "prompt": "bold",
        "bottom-toolbar": "ansibrightblack",
    }
)
INPUT_PLACEHOLDER = HTML("<ansibrightblack>Message, or / for commands…</ansibrightblack>")
CARET = "\u203a"
"""The prompt marker."""

_VALUE_WIDTH = 72
_MAX_PARAM_LINES = 14


def bottom_toolbar(state: str = "input") -> HTML:
    """Shortcut footer for the current REPL state."""
    hints = {
        "input": "Ctrl-C clear · Enter send · / commands · Ctrl-D quit",
        "consent": "[y]/Enter approve · [n] reject · Esc decide later",
        "choice": "type option numbers, e.g. 1 or 1,3 · empty line decides later",
    }
    return HTML(f"<ansibrightblack>{hints.get(state, '')}</ansibrightblack>")


def prompt_message(agent_name: str, *, pending: bool = False) -> HTML:
    """In-frame prompt prefix naming the active agent."""
    flag = " <ansiyellow>(awaiting decision)</ansiyellow>" if pending else ""
    return HTML(
        f"<ansibrightblack>[</ansibrightblack><ansicyan>{_escape(agent_name)}</ansicyan>"
        f"<ansibrightblack>]</ansibrightblack>{flag} <b><ansiblue>{CARET}</ansiblue></b> "
    )


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def add_idle_ctrl_c(kb: KeyBindings) -> None:
    """Ctrl-C clears a non-empty line and exits on an empty one."""

    @kb.add(Keys.ControlC, eager=True)
    def _on_ctrl_c(event: Any) -> None:
        buf = event.current_buffer
        if not buf.text:
            event.app.exit(exception=KeyboardInterrupt())
            return
        buf.reset()


@contextlib.contextmanager
def ignore_sigint() -> Iterator[None]:
    """Ignore SIGINT while a turn streams; the abort watcher reads Ctrl-C as a key."""
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def consume_abort_keys(key_presses: Iterable[Any], abort: asyncio.Event) -> None:
    """Set *abort* on Escape or Ctrl-C."""
    for key_press in key_presses:
        if key_press.key in (Keys.Escape, Keys.ControlC, "escape", "c-c"):
            abort.set()
            return


async def wait_for_abort(abort: asyncio.Event) -> None:
    """Block until *abort* is set, watching a TTY stdin for Escape or Ctrl-C."""
    if not sys.stdin.isatty():
        await abort.wait()
        return
    # pylint: disable-next=import-outside-toplevel
    from prompt_toolkit.input import create_input  # noqa: PLC0415 — needs a TTY

    try:
        inp = create_input()
    except Exception:  # pylint: disable=broad-exception-caught
        await abort.wait()
        return

    def keys_ready() -> None:
        consume_abort_keys(inp.read_keys(), abort)

    try:
        with inp.raw_mode(), inp.attach(keys_ready):
            await abort.wait()
    except Exception:  # pylint: disable=broad-exception-caught
        if not abort.is_set():
            await abort.wait()
    finally:
        closer = getattr(inp, "close", None)
        if callable(closer):
            closer()


_REVEAL_MIN_CHARS_PER_SECOND = 80.0
_REVEAL_CATCH_UP_SECONDS = 0.8


_ROLE_STYLE = {
    "investigator": "magenta",
    "mutator": "yellow",
    "visualizer": "green",
}
_DONE_ICON = {
    "succeeded": ("✓", "green"),
    "failed": ("✗", "red"),
    "refused": ("⊘", "yellow"),
    "paused": ("⏸", "yellow"),
    "stopped": ("■", "bright_black"),
}


def _seconds(value: float) -> str:
    return f"{value:.1f}s" if value < 60 else f"{int(value // 60)}m{int(value % 60):02d}s"


@dataclass
class _Step:
    """One row of the activity timeline."""

    key: str
    label: str
    kind: str
    agent: str
    subagent: str
    started: float
    status: str = "started"
    ended: float | None = None
    detail: str = ""
    note: str = ""
    children: list[_Step] = field(default_factory=list)

    @property
    def running(self) -> bool:
        return self.status == "started"


class TurnView:
    """One turn, live: the agent's steps as a timeline, then the answer as it streams.

    A single Rich ``Live`` draws both, so spinners keep turning while the
    answer arrives. When the turn ends the timeline folds into one summary
    line, keeping failures, and the answer stays.

    Text that arrives in a burst is revealed at a steady pace instead of all at
    once: the model API sends the whole answer at once when it answers right
    after a tool result, which is every answer that follows a subagent.
    """

    def __init__(
        self,
        console: Console,
        title: str,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Bind the console, the agent's name, and a clock (injectable for tests)."""
        self._console = console
        self._title = title
        self._clock = clock
        self._begun = clock()
        self._ended: float | None = None
        self._steps: list[_Step] = []
        self._by_key: dict[str, _Step] = {}
        self._note = ""
        self._text = ""
        self._shown = 0
        self._revealed_at = 0.0
        self._rate = _REVEAL_MIN_CHARS_PER_SECOND
        self._outcome = ""
        self._live: Live | None = None

    # ---- events --------------------------------------------------------------

    def start(self) -> None:
        """Begin drawing."""
        if self._live is None:
            self._live = Live(self, console=self._console, refresh_per_second=12, transient=False)
            self._live.start()

    def step(self, event: StepUpdate) -> None:
        """Record a step starting or finishing."""
        if event.step == "note" or not event.call_id:
            self._attach_note(event)
            return
        now = self._clock()
        existing = self._by_key.get(event.call_id)
        if existing is None:
            existing = _Step(
                key=event.call_id,
                label=event.label or event.step,
                kind=event.step,
                agent=event.agent,
                subagent=event.subagent,
                started=now,
            )
            self._by_key[event.call_id] = existing
            parent = self._parent_for(event.agent)
            (parent.children if parent else self._steps).append(existing)
        if event.status != "started":
            existing.status = event.status
            existing.ended = now
            existing.detail = event.detail
            existing.note = ""
        self._refresh()

    def note(self, text: str) -> None:
        """A plain progress line from a server that sends no structured steps."""
        self._note = text
        self._refresh()

    def append(self, chunk: str) -> None:
        """Add answer text."""
        if self._shown >= len(self._text):
            self._revealed_at = self._clock()
        self._text += chunk
        # Pace the backlog so it is all on screen within the catch-up window.
        backlog = len(self._text) - self._shown
        self._rate = max(_REVEAL_MIN_CHARS_PER_SECOND, backlog / _REVEAL_CATCH_UP_SECONDS)
        self._refresh()

    def _visible(self) -> str:
        """The answer revealed so far, advancing it at a readable pace."""
        if self._shown < len(self._text):
            now = self._clock()
            step = int((now - self._revealed_at) * self._rate)
            if step > 0:
                self._shown = min(len(self._text), self._shown + step)
                self._revealed_at = now
        return self._text[: self._shown]

    def _catch_up(self) -> None:
        """Let the reveal finish on screen before the last frame, within a second."""
        if self._live is None or not self._console.is_terminal:
            return
        deadline = time.monotonic() + _REVEAL_CATCH_UP_SECONDS + 0.2
        while self._shown < len(self._text) and time.monotonic() < deadline:
            self._live.refresh()
            time.sleep(1 / 30)

    @property
    def answering(self) -> bool:
        """Whether answer text has arrived."""
        return bool(self._text)

    def stop(self, outcome: str = "done") -> str:
        """Fold the timeline, draw the last frame, and return the answer text.

        *outcome* is ``done``, ``paused`` (waiting for the user), ``failed``,
        or ``aborted``. Steps still running take that outcome.
        """
        if self._outcome and self._live is None:
            return self._text
        self._outcome = outcome
        self._ended = self._clock()
        if outcome != "aborted":
            self._catch_up()
        self._shown = len(self._text)
        leftover = {"paused": "paused", "failed": "failed"}.get(outcome, "stopped")
        for step in self._walk():
            if step.running:
                step.status, step.ended = leftover, self._ended
        if self._live is not None:
            self._live.update(self)
            self._live.stop()
            self._live = None
        return self._text

    # ---- structure -------------------------------------------------------------

    def _walk(self) -> Iterator[_Step]:
        for step in self._steps:
            yield step
            yield from step.children

    def _parent_for(self, agent: str) -> _Step | None:
        """The running subagent step that *agent*'s work belongs under."""
        if not agent:
            return None
        candidates = [s for s in self._steps if s.kind == "subagent"]
        for step in reversed(candidates):
            if step.subagent == agent and step.running:
                return step
        for step in reversed(candidates):
            if step.running:
                return step
        return candidates[-1] if candidates else None

    def _attach_note(self, event: StepUpdate) -> None:
        target = self._parent_for(event.agent) if event.agent else None
        if target is None:
            running = [s for s in self._walk() if s.running]
            target = running[-1] if running else None
        if target is not None:
            target.note = event.label
        else:
            self._note = event.label
        self._refresh()

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.refresh()

    # ---- drawing ---------------------------------------------------------------

    def _icon(self, step: _Step) -> RenderableType:
        if step.running:
            return Spinner("dots", style="cyan")
        mark, style = _DONE_ICON.get(step.status, ("•", "white"))
        return Text(mark, style=style)

    def _duration(self, step: _Step) -> Text:
        end = step.ended if step.ended is not None else self._clock()
        return Text(_seconds(end - step.started), style="bright_black")

    def _label(self, step: _Step) -> Text:
        text = Text()
        if step.kind == "subagent" and step.subagent:
            role = _ROLE_STYLE.get(step.subagent, "cyan")
            text.append(f"{step.subagent}  ", style=f"bold {role}")
            text.append(step.label)
        elif step.kind == "approval":
            text.append(step.label, style="bold yellow")
        elif step.kind == "question":
            text.append(step.label, style="bold cyan")
        else:
            text.append(step.label)
        if step.note and step.running:
            text.append(f"\n↳ {step.note}", style="italic bright_black")
        if step.status == "failed" and step.detail:
            text.append(f"\n{' '.join(step.detail.split())[:160]}", style="red")
        return text

    def _child(self, step: _Step, *, last: bool) -> Table:
        row = Table.grid(padding=(0, 1))
        row.add_column(width=1, style="bright_black")
        row.add_column(width=2)
        row.add_column(ratio=1)
        row.add_row("└" if last else "├", self._icon(step), self._label(step))
        return row

    def _timeline(self) -> Table:
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(width=2)
        table.add_column(ratio=1)
        table.add_column(justify="right", no_wrap=True)
        for step in self._steps:
            table.add_row(self._icon(step), self._label(step), self._duration(step))
            for index, child in enumerate(step.children):
                last = index == len(step.children) - 1
                table.add_row(Text(""), self._child(child, last=last), self._duration(child))
        idle = not any(s.running for s in self._walk())
        if idle and not self._outcome:
            waiting = Text(self._note or "thinking", style="italic bright_black")
            table.add_row(Spinner("dots", style="cyan"), waiting, Text(""))
        return table

    def _summary(self) -> Text:
        steps = list(self._walk())
        elapsed = _seconds((self._ended or self._clock()) - self._begun)
        roles = [s.subagent for s in self._steps if s.kind == "subagent" and s.subagent]
        mark, style = {
            "done": ("✓", "green"),
            "paused": ("⏸", "yellow"),
            "failed": ("✗", "red"),
            "aborted": ("■", "bright_black"),
        }.get(self._outcome, ("•", "white"))
        line = Text()
        line.append(f"{mark} ", style=style)
        label = {"paused": "waiting for you", "failed": "failed", "aborted": "aborted"}.get(
            self._outcome, "done"
        )
        line.append(label, style=f"bold {style}")
        tool_steps = [s for s in steps if s.kind == "tool"]
        details = [f"{len(steps)} steps"] if steps else []
        if tool_steps:
            details.append(f"{len(tool_steps)} tool calls")
        if roles:
            details.append(" → ".join(dict.fromkeys(roles)))
        details.append(elapsed)
        line.append("  " + " · ".join(details), style="bright_black")
        return line

    def _activity(self) -> RenderableType:
        if self._outcome:
            failures = [s for s in self._walk() if s.status in ("failed", "refused")]
            parts: list[RenderableType] = [self._summary()]
            for step in failures:
                detail = " ".join(step.detail.split())[:160]
                parts.append(
                    Text.assemble(
                        ("  ✗ ", "red"), (step.label, "red"), (f"  {detail}", "bright_black")
                    )
                )
            return Padding(Group(*parts), (0, 1))
        elapsed = _seconds(self._clock() - self._begun)
        return Panel(
            self._timeline(),
            title=Text.assemble((f" {self._title} ", "bold cyan"), ("working ", "bright_black")),
            title_align="left",
            subtitle=Text(f" {elapsed} · Esc abort ", style="bright_black"),
            subtitle_align="right",
            border_style="bright_black",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _answer(self) -> RenderableType | None:
        visible = self._visible()
        if not visible:
            return None
        cursor = "" if self._outcome else " ▍"
        return Panel(
            Markdown(visible + cursor),
            title=Text(f" {self._title} ", style="bold cyan"),
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def __rich__(self) -> RenderableType:
        """The current frame."""
        answer = self._answer()
        if answer is None:
            return self._activity()
        return Group(self._activity(), answer)


def agent_panel(text: str, title: str) -> Panel:
    """A finished agent message."""
    return Panel(
        Markdown(text),
        title=Text(f" {title} ", style="bold cyan"),
        title_align="left",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def user_panel(text: str, *, files: list[str] | None = None) -> Panel:
    """A message the user sent, with the names of any attached files."""
    body = Text(text)
    for label in files or []:
        body.append(f"\n📎 {label}", style="dim")
    return Panel(
        body,
        title=Text(" You ", style="bold blue"),
        title_align="right",
        border_style="blue",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def error_panel(text: str, title: str = "error") -> Panel:
    """Something went wrong."""
    return Panel(
        Text(text, style="red"),
        title=Text(f" {title} ", style="bold red"),
        title_align="left",
        border_style="red",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _wrap(value: str) -> list[str]:
    lines: list[str] = []
    for paragraph in value.strip().splitlines():
        lines.extend(textwrap.wrap(paragraph, width=_VALUE_WIDTH) or [""])
    return lines


def _parameters_lines(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped or stripped in ("{}", "null"):
        return []
    try:
        parsed = json.loads(stripped)
        if not parsed:
            return []
        stripped = json.dumps(parsed, ensure_ascii=False, indent=2)
    except json.JSONDecodeError:
        pass
    lines = _wrap(stripped)
    if len(lines) > _MAX_PARAM_LINES:
        hidden = len(lines) - _MAX_PARAM_LINES + 1
        lines = [*lines[: _MAX_PARAM_LINES - 1], f"… ({hidden} more lines)"]
    return lines


def _change_set(raw: str) -> list[dict[str, Any]] | None:
    """The changes of a ``submit_change_set`` approval, or ``None`` for another tool."""
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    changes = parsed.get("changes") if isinstance(parsed, dict) else None
    if not isinstance(changes, list):
        return None
    return [change for change in changes if isinstance(change, dict)]


def _argument_lines(arguments: Any, *, limit: int = 6) -> list[tuple[str, str]]:
    """Key/value pairs for one change, flattened and shortened for the card."""
    if not isinstance(arguments, dict):
        return [("", _short(json.dumps(arguments, ensure_ascii=False)))] if arguments else []
    pairs = [
        (
            str(key),
            _short(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)),
        )
        for key, value in arguments.items()
    ]
    if len(pairs) > limit:
        pairs = [*pairs[: limit - 1], ("…", f"{len(pairs) - limit + 1} more")]
    return pairs


def _short(value: str, width: int = 64) -> str:
    flat = " ".join(value.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _change_card(number: int, change: dict[str, Any]) -> Table:
    tool = str(change.get("tool_name") or "unknown")
    product, _, action = tool.partition("__")
    card = Table.grid(padding=(0, 1))
    card.add_column(width=3, justify="right")
    card.add_column(ratio=1)
    head = Text()
    head.append(action or product, style="bold")
    if action:
        head.append(f"  {product}", style="bright_black")
    card.add_row(Text(f"{number}.", style="bold yellow"), head)
    purpose = str(change.get("purpose") or "").strip()
    if purpose:
        card.add_row(Text(""), Text(purpose, style="italic"))
    args = Table.grid(padding=(0, 2))
    args.add_column(style="bright_black", no_wrap=True)
    args.add_column()
    for key, value in _argument_lines(change.get("arguments")):
        args.add_row(key, value)
    if args.row_count:
        card.add_row(Text(""), args)
    return card


def consent_panel(requests: list[ConsentRequest]) -> Panel:
    """What the agent wants to do, awaiting approval."""
    blocks: list[RenderableType] = []
    total = 0
    for request in requests:
        changes = _change_set(request.parameters)
        if changes is not None:
            for change in changes:
                total += 1
                if blocks:
                    blocks.append(Text(""))
                blocks.append(_change_card(total, change))
            continue
        total += 1
        if blocks:
            blocks.append(Text(""))
        body = Text()
        body.append(f"{total}. ", style="bold yellow")
        body.append(f"{request.tool_name or 'unknown'}\n", style="bold")
        for label, value in (("category", request.category), ("why", request.description)):
            if value.strip():
                body.append(f"   {label}  ", style="bright_black")
                body.append(" ".join(value.split()) + "\n")
        for line in _parameters_lines(request.parameters):
            body.append(f"   {line}\n")
        blocks.append(body)
    noun = "change" if total == 1 else "changes"
    blocks.append(Text(""))
    blocks.append(Text("Nothing has been written yet.", style="bright_black"))
    return Panel(
        Group(*blocks),
        title=Text.assemble((" approval needed ", "bold yellow"), (f"· {total} {noun} ", "yellow")),
        title_align="left",
        border_style="yellow",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def choice_panel(requests: list[ChoiceRequest]) -> Panel:
    """Questions the agent needs answered."""
    body = Text()
    for request in requests:
        body.append(f"{request.question}\n", style="bold")
        if request.allow_multiple:
            body.append("  (pick one or more)\n", style="dim")
        for number, option in enumerate(request.options, start=1):
            body.append(f"  [{number}] ", style="cyan")
            body.append(f"{option.label}\n")
            if option.description:
                body.append(f"      {option.description}\n", style="dim")
        body.append("\n")
    return Panel(
        body,
        title=Text(" choose ", style="bold yellow"),
        title_align="left",
        border_style="yellow",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def chart_panel(chart: ChartSpec) -> Panel:
    """A chart as a table; the terminal does not draw plots."""
    table = Table(box=None, show_header=True, header_style="dim")
    table.add_column(chart.x_label or "x")
    for series in chart.series:
        table.add_column(series.name or chart.y_label or "y", justify="right")
    xs: list[str] = []
    for series in chart.series:
        for point in series.points:
            if point.x not in xs:
                xs.append(point.x)
    lookup = [{p.x: p.y for p in series.points} for series in chart.series]
    for x in xs:
        table.add_row(x, *[f"{values[x]:,.2f}" if x in values else "" for values in lookup])
    parts: list[Any] = [table]
    if chart.caption:
        parts.append(Text(chart.caption, style="dim"))
    return Panel(
        Group(*parts),
        title=f"chart · {chart.kind} · {chart.title}".rstrip(" ·"),
        title_align="left",
        border_style="magenta",
    )


def _consent_keys() -> KeyBindings:
    kb = KeyBindings()

    @kb.add("y")
    @kb.add("Y")
    @kb.add("enter")
    def _approve(event: Any) -> None:
        event.app.exit(result=True)

    @kb.add("n")
    @kb.add("N")
    def _reject(event: Any) -> None:
        event.app.exit(result=False)

    @kb.add("escape", eager=True)
    def _later(event: Any) -> None:
        event.app.exit(result=None)

    return kb


async def ask_consent() -> bool | None:
    """``True`` approve, ``False`` reject, ``None`` decide later."""
    picker: PromptSession[bool | None] = PromptSession(
        key_bindings=_consent_keys(),
        bottom_toolbar=bottom_toolbar("consent"),
        style=INPUT_STYLE,
    )
    message = FormattedText(
        [
            ("ansigreen", "[y]"),
            ("", " approve   "),
            ("ansired", "[n]"),
            ("", " reject   "),
            ("ansibrightblack", "Esc"),
            ("", " later  "),
        ]
    )
    try:
        with patch_stdout():
            return await picker.prompt_async(message)
    except (EOFError, KeyboardInterrupt):
        return None


def parse_picks(raw: str, request: ChoiceRequest) -> list[str] | None:
    """Map ``"1,3"`` onto option ids; ``None`` when the input is invalid."""
    tokens = [token for token in raw.replace(",", " ").split() if token]
    if not tokens:
        return None
    ids: list[str] = []
    for token in tokens:
        if not token.isdigit() or not 1 <= int(token) <= len(request.options):
            return None
        option_id = request.options[int(token) - 1].id
        if option_id not in ids:
            ids.append(option_id)
    if len(ids) > 1 and not request.allow_multiple:
        return None
    return ids


async def ask_choices(requests: list[ChoiceRequest]) -> dict[str, list[str]] | None:
    """Ask each question in turn; ``None`` when the user backs out."""
    picker: PromptSession[str] = PromptSession(
        bottom_toolbar=bottom_toolbar("choice"), style=INPUT_STYLE
    )
    answers: dict[str, list[str]] = {}
    for request in requests:
        while True:
            try:
                with patch_stdout():
                    raw = await picker.prompt_async(f"{request.question} {CARET} ")
            except (EOFError, KeyboardInterrupt):
                return None
            if not raw.strip():
                return None
            picks = parse_picks(raw, request)
            if picks is not None:
                answers[request.request_id] = picks
                break
            limit = "one or more numbers" if request.allow_multiple else "one number"
            print(f"  enter {limit} from 1 to {len(request.options)}")
    return answers

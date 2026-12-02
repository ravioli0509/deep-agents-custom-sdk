"""Project LangGraph stream output onto wire events."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from time import monotonic
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.tools import BaseTool

from deep_agents_sdk.integrations.deepagents.ask_user import ASK_USER_TOOL
from deep_agents_sdk.integrations.deepagents.change_set import SUBMIT_CHANGE_SET_TOOL
from deep_agents_sdk.integrations.deepagents.middleware import UsageLedger
from deep_agents_sdk.integrations.deepagents.progress import PROGRESS_KEY
from deep_agents_sdk.integrations.deepagents.subagents import (
    INVESTIGATOR,
    MUTATOR,
    TASK_TOOL,
    VISUALIZER,
)
from deep_agents_sdk.integrations.mcp.tools import langchain_tool_display_name
from deep_agents_sdk.models import (
    CHARTS_KEY,
    ChartSpec,
    StreamChart,
    StreamChunk,
    StreamComplete,
    StreamEvent,
    StreamThought,
)
from deep_agents_sdk.models.stream_event import StepKind
from deep_agents_sdk.plugin import ProgressLabels


def _display_names(tools: Sequence[BaseTool]) -> dict[str, str]:
    """Map model-visible tool names to their human-facing labels."""
    names: dict[str, str] = {}
    for tool in tools:
        label = langchain_tool_display_name(tool)
        if label:
            names[tool.name] = label
    return names


def _chunk_text(chunk: Any) -> str:
    """Extract plain text from a streamed message chunk."""
    if not isinstance(chunk, (AIMessageChunk, AIMessage)):
        return ""
    text = chunk.text
    return text if isinstance(text, str) else ""


def _tool_messages(update: Any) -> list[ToolMessage]:
    """Pull completed tool results out of one ``updates`` payload."""
    if not isinstance(update, dict):
        return []
    found: list[ToolMessage] = []
    for node_state in update.values():
        if not isinstance(node_state, dict):
            continue
        for message in node_state.get("messages") or []:
            if isinstance(message, ToolMessage):
                found.append(message)
    return found


def _charts(update: Any) -> list[ChartSpec]:
    """Pull charts a subagent just published out of one ``updates`` payload."""
    if not isinstance(update, dict):
        return []
    found: list[ChartSpec] = []
    for node_state in update.values():
        if isinstance(node_state, dict):
            found.extend(
                chart for chart in node_state.get(CHARTS_KEY) or [] if isinstance(chart, ChartSpec)
            )
    return found


PROGRESS_TOOL = "progress"
# Mutator progress: a thought every this many drafted items, at most this often.
_DRAFT_STEP = 5
_DRAFT_MIN_INTERVAL_SECONDS = 3.0


def _split(item: Any) -> tuple[tuple[str, ...], str, Any]:
    """Normalise a stream item to ``(namespace, mode, payload)``."""
    if len(item) == 3:
        namespace, mode, payload = item
        return tuple(namespace or ()), mode, payload
    mode, payload = item
    return (), mode, payload


def _chunk_fragment(chunk: Any) -> str:
    """All generated text in a chunk, including streamed tool-call arguments."""
    parts = [_chunk_text(chunk)]
    for call in getattr(chunk, "tool_call_chunks", None) or []:
        args = call.get("args") if isinstance(call, dict) else None
        if isinstance(args, str):
            parts.append(args)
    if not isinstance(chunk, AIMessageChunk):
        # A model that does not stream delivers the whole reply at once.
        parts.extend(
            json.dumps(call.get("args"), ensure_ascii=False)
            for call in getattr(chunk, "tool_calls", None) or []
        )
    return "".join(parts)


def _issued_calls(update: Any) -> list[Any]:
    """Pull tool calls the model just issued out of one ``updates`` payload."""
    if not isinstance(update, dict):
        return []
    calls: list[Any] = []
    for node_state in update.values():
        if not isinstance(node_state, dict):
            continue
        for message in node_state.get("messages") or []:
            if isinstance(message, AIMessage):
                calls.extend(message.tool_calls or [])
    return calls


def _label(
    name: str, args: dict[str, Any], labels: dict[str, str], progress: ProgressLabels
) -> str | None:
    """Name a tool call for the user, or ``None`` to keep it off the wire."""
    if name == TASK_TOOL:
        task_labels = {
            INVESTIGATOR: progress.investigating,
            MUTATOR: progress.drafting,
            VISUALIZER: progress.visualizing,
        }
        return task_labels.get(str(args.get("subagent_type") or ""), "作業を任せています")
    if name == SUBMIT_CHANGE_SET_TOOL:
        return progress.submitting
    if name == ASK_USER_TOOL:
        return progress.asking
    if name in labels:
        return labels[name]
    if "__" in name:
        return name.split("__", 1)[1]
    return None


def _step_kind(name: str) -> StepKind:
    """Say what kind of step a tool call is, for the client's timeline."""
    if name == TASK_TOOL:
        return "subagent"
    if name == SUBMIT_CHANGE_SET_TOOL:
        return "approval"
    if name == ASK_USER_TOOL:
        return "question"
    return "tool"


def _agent_of(namespace: tuple[str, ...], agents: dict[tuple[str, ...], str]) -> str | None:
    """The agent that owns *namespace*: ``None`` for the coordinator."""
    if not namespace:
        return None
    return agents.get(namespace) or "subagent"


async def stream_events(
    stream: AsyncIterator[Any],
    *,
    tools: Sequence[BaseTool] = (),
    usage: UsageLedger,
    progress: ProgressLabels | None = None,
) -> AsyncIterator[StreamEvent]:
    """Convert a LangGraph multi-mode stream into :class:`StreamEvent` items."""
    labels = _display_names(tools)
    progress = progress or ProgressLabels()
    answer: list[str] = []
    tool_calls = 0
    started: dict[str, StreamThought] = {}
    # Which agent each subgraph namespace belongs to, read off its model stream.
    agents: dict[tuple[str, ...], str] = {}
    drafted: dict[tuple[str, ...], str] = {}
    last_draft: dict[tuple[str, ...], tuple[int, float]] = {}
    charted: list[ChartSpec] = []

    async for item in stream:
        namespace, mode, payload = _split(item)
        if mode == "messages":
            chunk, metadata = payload if isinstance(payload, tuple) else (payload, {})
            if not namespace:
                text = _chunk_text(chunk)
                if text:
                    answer.append(text)
                    yield StreamChunk(text=text)
                continue
            agent = str((metadata or {}).get("lc_agent_name") or "")
            if agent:
                agents.setdefault(namespace, agent)
            if agent != MUTATOR:
                continue
            # Count drafts in the structured reply so a long draft shows progress.
            drafted[namespace] = drafted.get(namespace, "") + _chunk_fragment(chunk)
            count = drafted[namespace].count(progress.drafted_marker)
            shown, at = last_draft.get(namespace, (0, float("-inf")))
            now = monotonic()
            if count >= shown + _DRAFT_STEP and now - at >= _DRAFT_MIN_INTERVAL_SECONDS:
                last_draft[namespace] = (count, now)
                yield StreamThought(
                    tool_name=MUTATOR,
                    display_name=progress.drafted.format(count=count),
                    status="started",
                    step="note",
                    agent=MUTATOR,
                )
        elif mode == "custom":
            label = payload.get(PROGRESS_KEY) if isinstance(payload, dict) else None
            if isinstance(label, str) and label:
                yield StreamThought(
                    tool_name=PROGRESS_TOOL,
                    display_name=label,
                    status="started",
                    step="note",
                    agent=_agent_of(namespace, agents),
                )
        elif mode == "updates":
            # Only the subagent's own write is this turn's chart. The coordinator's
            # copy of the channel also carries charts from earlier turns.
            if namespace:
                for chart in _charts(payload):
                    if chart not in charted:
                        charted.append(chart)
                        yield StreamChart(chart=chart)
            for call in _issued_calls(payload):
                call_id = str(call.get("id") or "")
                name = str(call.get("name") or "")
                args = dict(call.get("args") or {})
                label = _label(name, args, labels, progress)
                if label is None or call_id in started:
                    continue
                thought = StreamThought(
                    tool_name=name,
                    display_name=label,
                    status="started",
                    call_id=call_id or None,
                    step=_step_kind(name),
                    agent=_agent_of(namespace, agents),
                    subagent=str(args.get("subagent_type") or "") or None
                    if name == TASK_TOOL
                    else None,
                )
                started[call_id] = thought
                yield thought
            for message in _tool_messages(payload):
                call_id = str(message.tool_call_id or "")
                opened = started.pop(call_id, None)
                name = message.name or "unknown_tool"
                label = opened.display_name if opened else _label(name, {}, labels, progress)
                if not namespace:
                    tool_calls += 1
                elif label is None:
                    continue
                failed = message.status == "error"
                yield StreamThought(
                    tool_name=name,
                    display_name=label,
                    status="failed" if failed else "succeeded",
                    detail=str(message.content)[:500] if failed else None,
                    call_id=call_id or None,
                    step=opened.step if opened else _step_kind(name),
                    agent=opened.agent if opened else _agent_of(namespace, agents),
                    subagent=opened.subagent if opened else None,
                )

    yield StreamComplete(text="".join(answer), usage=usage.usage, tool_calls=tool_calls)

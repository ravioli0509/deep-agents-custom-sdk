"""A2A wire shapes for the chat REPL: outbound messages and inbound stream events.

Pure functions only, so the projection is testable without a terminal or a server.
The dialect is the one :mod:`deep_agents_sdk.core.a2a_executor` speaks.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from a2a.types import Message, Part, Role, StreamResponse, TaskState
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value  # pylint: disable=no-name-in-module

from deep_agents_sdk.models import (
    CHOICE_REQUEST_KIND,
    CHOICE_RESPONSE_KIND,
    CONSENT_REQUEST_KIND,
    CONSENT_RESPONSE_KIND,
    ChoiceRequest,
    ChoiceResponse,
    ConsentRequest,
    ConsentResponse,
)
from deep_agents_sdk.models.chart import CHART_KIND, ChartSpec
from deep_agents_sdk.models.stream_event import STEP_KIND

TERMINAL_STATES = frozenset(
    {
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_REJECTED,
        TaskState.TASK_STATE_INPUT_REQUIRED,
        TaskState.TASK_STATE_AUTH_REQUIRED,
    }
)
"""States that end one streamed turn. Input-required pauses it for the user."""


@dataclass(frozen=True, slots=True)
class TaskStarted:
    """The server opened (or reopened) a task for this turn."""

    task_id: str
    context_id: str


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A piece of the streamed answer."""

    text: str


@dataclass(frozen=True, slots=True)
class Progress:
    """A working-state status line, e.g. ``running: search pages``."""

    text: str


@dataclass(frozen=True, slots=True)
class StepUpdate:
    """One step of the agent's work started or finished: a tool, a subagent, a note."""

    label: str
    status: str
    step: str = "tool"
    call_id: str = ""
    agent: str = ""
    subagent: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ChartReceived:
    """A chart the agent sent as data."""

    chart: ChartSpec


@dataclass(frozen=True, slots=True)
class TurnEnded:
    """The turn reached a terminal or input-required state."""

    state: int
    task_id: str
    text: str = ""
    consents: list[ConsentRequest] = field(default_factory=list)
    choices: list[ChoiceRequest] = field(default_factory=list)


type StreamEvent = TaskStarted | TextChunk | Progress | StepUpdate | ChartReceived | TurnEnded


def state_label(state: int) -> str:
    """Return ``input-required`` for ``TASK_STATE_INPUT_REQUIRED``."""
    try:
        name = TaskState.Name(state)  # type: ignore[arg-type]
    except ValueError:
        return str(state)
    return name.removeprefix("TASK_STATE_").lower().replace("_", "-")


def _data_value(payload: dict[str, Any]) -> Value:
    value = Value()
    ParseDict(payload, value)
    return value


def _data_payload(part: Part) -> dict[str, Any] | None:
    if not part.HasField("data"):
        return None
    decoded = MessageToDict(part.data)
    return decoded if isinstance(decoded, dict) else None


def _text(parts: Any) -> str:
    return "".join(part.text for part in parts if part.text)


def _consents(parts: Any) -> list[ConsentRequest]:
    found: list[ConsentRequest] = []
    for part in parts:
        payload = _data_payload(part)
        if payload and payload.get("kind") == CONSENT_REQUEST_KIND:
            inner = payload.get("data")
            if isinstance(inner, dict):
                found.append(ConsentRequest.model_validate(inner))
    return found


def _choices(parts: Any) -> list[ChoiceRequest]:
    found: list[ChoiceRequest] = []
    for part in parts:
        payload = _data_payload(part)
        if payload and payload.get("kind") == CHOICE_REQUEST_KIND:
            inner = payload.get("data")
            if isinstance(inner, dict):
                found.append(ChoiceRequest.model_validate(inner))
    return found


def _charts(parts: Any) -> list[ChartSpec]:
    found: list[ChartSpec] = []
    for part in parts:
        payload = _data_payload(part)
        if payload and payload.get("kind") == CHART_KIND:
            spec = payload.get("chart")
            if isinstance(spec, dict):
                found.append(ChartSpec.model_validate(spec))
    return found


def _steps(parts: Any) -> list[StepUpdate]:
    found: list[StepUpdate] = []
    for part in parts:
        payload = _data_payload(part)
        if not payload or payload.get("kind") != STEP_KIND:
            continue
        found.append(
            StepUpdate(
                label=str(payload.get("label") or ""),
                status=str(payload.get("status") or "started"),
                step=str(payload.get("step") or "tool"),
                call_id=str(payload.get("call_id") or ""),
                agent=str(payload.get("agent") or ""),
                subagent=str(payload.get("subagent") or ""),
                detail=str(payload.get("detail") or ""),
            )
        )
    return found


def project(response: StreamResponse) -> list[StreamEvent]:
    """Map one A2A stream response onto REPL events."""
    which = response.WhichOneof("payload")
    if which == "task":
        return [TaskStarted(task_id=response.task.id, context_id=response.task.context_id)]
    if which == "artifact_update":
        parts = response.artifact_update.artifact.parts
        events: list[StreamEvent] = [ChartReceived(chart) for chart in _charts(parts)]
        text = _text(parts)
        if text:
            events.append(TextChunk(text))
        return events
    if which == "message":
        text = _text(response.message.parts)
        return [TextChunk(text)] if text else []
    if which == "status_update":
        update = response.status_update
        state = update.status.state
        parts = update.status.message.parts if update.status.HasField("message") else []
        if state in TERMINAL_STATES:
            return [
                TurnEnded(
                    state=state,
                    task_id=update.task_id,
                    text=_text(parts),
                    consents=_consents(parts),
                    choices=_choices(parts),
                )
            ]
        steps = _steps(parts)
        if steps:
            return list(steps)
        text = _text(parts)
        return [Progress(text)] if text else []
    return []


def user_message(
    text: str,
    *,
    context_id: str,
    task_id: str | None = None,
    extra_parts: list[Part] | None = None,
) -> Message:
    """Build one outbound user message on *context_id*."""
    parts = [Part(text=text)] if text else []
    parts.extend(extra_parts or [])
    return Message(
        message_id=str(uuid.uuid4()),
        context_id=context_id,
        task_id=task_id or "",
        role=Role.ROLE_USER,
        parts=parts,
    )


def consent_reply_parts(requests: list[ConsentRequest], *, granted: bool) -> list[Part]:
    """Answer every pending consent request with one decision."""
    return [
        Part(
            data=_data_value(
                {
                    "kind": CONSENT_RESPONSE_KIND,
                    "data": ConsentResponse(
                        request_id=request.request_id,
                        tool_name=request.tool_name,
                        granted=granted,
                    ).model_dump(by_alias=True),
                }
            )
        )
        for request in requests
    ]


def choice_reply_parts(selected: dict[str, list[str]]) -> list[Part]:
    """Answer pending pick-lists: request id to chosen option ids."""
    return [
        Part(
            data=_data_value(
                {
                    "kind": CHOICE_RESPONSE_KIND,
                    "data": ChoiceResponse(request_id=request_id, selected=ids).model_dump(
                        by_alias=True
                    ),
                }
            )
        )
        for request_id, ids in selected.items()
    ]

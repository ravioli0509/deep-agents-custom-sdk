"""Translate between LangGraph interrupts and A2A consent/choice data parts."""

from __future__ import annotations

import json
from typing import Any

from a2a.server.agent_execution import RequestContext
from google.protobuf.json_format import MessageToDict
from pydantic import BaseModel

from deep_agents_sdk.models import (
    CHOICE_INTERRUPT_KIND,
    CHOICE_RESPONSE_KIND,
    CONSENT_RESPONSE_KIND,
    ChoiceOption,
    ChoiceRequest,
    ChoiceResponse,
    ConsentRequest,
    ConsentResponse,
)


def _public_tool_args(args: Any) -> Any:
    """Drop internal freshness fingerprints from the approval card."""
    if not isinstance(args, dict):
        return args
    changes = args.get("changes")
    if not isinstance(changes, list):
        return args
    return {
        **args,
        "changes": [
            {key: value for key, value in item.items() if key != "assumed"}
            if isinstance(item, dict)
            else item
            for item in changes
        ],
    }


def consent_requests_from_interrupt(value: Any) -> list[ConsentRequest]:
    """Build consent requests from one LangGraph interrupt payload."""
    if not isinstance(value, dict):
        return []
    actions = value.get("action_requests") or []
    requests: list[ConsentRequest] = []
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            continue
        args = _public_tool_args(action.get("args") or {})
        requests.append(
            ConsentRequest(
                request_id=str(index),
                tool_name=str(action.get("name", "")),
                description=str(action.get("description", "")),
                parameters=json.dumps(args, ensure_ascii=False, indent=2),
            )
        )
    return requests


def _models_from_data_parts[ModelT: BaseModel](
    context: RequestContext, *, kind: str, model: type[ModelT]
) -> list[ModelT]:
    """Parse A2A DataParts of *kind* into *model* instances."""
    message = context.message
    if message is None:
        return []
    found: list[ModelT] = []
    for part in message.parts:
        if not part.HasField("data"):
            continue
        payload = MessageToDict(part.data)
        if payload.get("kind") != kind:
            continue
        inner = payload.get("data")
        if isinstance(inner, dict):
            found.append(model.model_validate(inner))
    return found


def consent_responses_from_context(context: RequestContext) -> list[ConsentResponse]:
    """Read the user's decisions off the inbound message."""
    return _models_from_data_parts(context, kind=CONSENT_RESPONSE_KIND, model=ConsentResponse)


def decisions_payload(
    requests: list[ConsentRequest], responses: list[ConsentResponse]
) -> dict[str, list[dict[str, str]]]:
    """Build the resume payload LangGraph's HITL middleware expects."""
    granted = {response.request_id: response.granted for response in responses}
    decisions: list[dict[str, str]] = []
    for request in requests:
        approved = granted.get(request.request_id, False)
        decisions.append({"type": "approve"} if approved else {"type": "reject"})
    return {"decisions": decisions}


def choice_requests_from_interrupt(value: Any, *, interrupt_id: str) -> list[ChoiceRequest]:
    """Build a pick-list request from one ``ask_user`` interrupt payload."""
    if not isinstance(value, dict) or value.get("kind") != CHOICE_INTERRUPT_KIND:
        return []
    question = str(value.get("question") or "").strip()
    raw_options = value.get("options") or []
    options: list[ChoiceOption] = []
    for item in raw_options:
        if not isinstance(item, dict):
            continue
        option_id = str(item.get("id") or "").strip()
        label = str(item.get("label") or "").strip()
        if not option_id or not label:
            continue
        options.append(
            ChoiceOption(id=option_id, label=label, description=str(item.get("description") or ""))
        )
    if not question or len(options) < 2:
        return []
    return [
        ChoiceRequest(
            request_id=interrupt_id,
            question=question,
            options=options,
            allow_multiple=bool(value.get("allow_multiple")),
        )
    ]


def choice_responses_from_context(context: RequestContext) -> list[ChoiceResponse]:
    """Read the user's picks off the inbound message."""
    return _models_from_data_parts(context, kind=CHOICE_RESPONSE_KIND, model=ChoiceResponse)


def choice_resume(requests: list[ChoiceRequest], responses: list[ChoiceResponse]) -> Any:
    """Build the resume value ``ask_user``'s ``interrupt()`` returns."""
    selected = {item.request_id: list(item.selected) for item in responses}
    if len(requests) == 1:
        return selected.get(requests[0].request_id, [])
    return {request.request_id: selected.get(request.request_id, []) for request in requests}

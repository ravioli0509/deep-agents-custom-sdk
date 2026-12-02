"""Harness middleware: tool surface, token usage tracking, and the mutation tripwire."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from deep_agents_sdk.integrations.deepagents.change_set import (
    FROM_DRAFT,
    SUBMIT_CHANGE_SET_TOOL,
    argument_error,
)
from deep_agents_sdk.integrations.deepagents.cud_plan import plan_changes
from deep_agents_sdk.integrations.deepagents.progress import progress_writer
from deep_agents_sdk.integrations.deepagents.safety import budget_violations
from deep_agents_sdk.models import CUD_PLAN_KEY, Change, SafetyPolicy, TokenUsage
from deep_agents_sdk.plugin import DraftHandler, Plan, freshness_of, handler_for
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_TASK_TOOL = "task"
_REFUSAL_HEADER = "登録内容を検証できませんでした。以下を確認してください。\n"

_TASK_PROMPT_SENTENCE = (
    "the agent sees only the prompt you give it and returns a single final report. "
    "Put full detail in the prompt"
)
_TASK_DESCRIPTION_SENTENCE = (
    "the agent sees only the `description` you give it and returns a single final report. "
    "Put full detail in `description`. Do not pass a `prompt` argument"
)


def _clarify_task_tool(tool: Any) -> None:
    """Point the task-tool prose at ``description``."""
    description = getattr(tool, "description", None)
    if not isinstance(description, str) or _TASK_PROMPT_SENTENCE not in description:
        return
    tool.description = description.replace(_TASK_PROMPT_SENTENCE, _TASK_DESCRIPTION_SENTENCE, 1)


def _fold_task_instructions(tool_call: dict[str, Any]) -> dict[str, Any] | None:
    """Move a stray ``prompt`` argument into ``description``."""
    if tool_call.get("name") != _TASK_TOOL:
        return None
    args = dict(tool_call.get("args") or {})
    if "prompt" not in args:
        return None
    instructions = str(args.pop("prompt") or "").strip()
    description = str(args.get("description") or "").strip()
    if instructions and instructions not in description:
        args["description"] = f"{description}\n\n{instructions}".strip()
    return {**tool_call, "args": args}


class ToolSurfaceMiddleware(AgentMiddleware):
    """Strip harness-provided built-ins from the model's tool list."""

    def __init__(self, *, keep: frozenset[str]) -> None:
        """Restrict the model's tools to *keep*."""
        super().__init__()
        self._keep = keep

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Narrow ``request.tools`` before the model sees it."""
        kept = [tool for tool in request.tools if _tool_name(tool) in self._keep]
        for tool in kept:
            _clarify_task_tool(tool)
        dropped = len(request.tools) - len(kept)
        if not dropped:
            return await handler(request)
        logger.debug("ToolSurfaceMiddleware dropped %d built-in tools", dropped)
        return await handler(request.override(tools=kept))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Fold a ``prompt`` argument into ``description`` before ``task`` runs."""
        rewritten = _fold_task_instructions(dict(request.tool_call))
        if rewritten is None:
            return await handler(request)
        return await handler(request.override(tool_call=rewritten))  # type: ignore[arg-type]


def _tool_name(tool: Any) -> str:
    """Best-effort tool name for a ``BaseTool`` or a raw provider tool dict."""
    name = getattr(tool, "name", None)
    if isinstance(name, str):
        return name
    if isinstance(tool, dict):
        raw = tool.get("name")
        if isinstance(raw, str):
            return raw
    return ""


@dataclass
class UsageLedger:
    """Mutable per-turn token usage tally."""

    usage: TokenUsage = field(default_factory=TokenUsage)

    def record(self, message: AIMessage) -> None:
        """Fold one model response's usage into the running total."""
        meta = getattr(message, "usage_metadata", None) or {}
        details = meta.get("input_token_details") or {}
        self.usage = self.usage.merged(
            TokenUsage(
                input_tokens=int(meta.get("input_tokens") or 0),
                output_tokens=int(meta.get("output_tokens") or 0),
                cache_read_input_tokens=int(details.get("cache_read") or 0),
                cache_creation_input_tokens=int(details.get("cache_creation") or 0),
                model_calls=1,
            )
        )


class UsageMiddleware(AgentMiddleware):
    """Accumulate token usage for every model call in the turn."""

    def __init__(self, ledger: UsageLedger) -> None:
        """Record into *ledger*."""
        super().__init__()
        self._ledger = ledger

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Invoke the model and fold its reported usage into the ledger."""
        response = await handler(request)
        for message in getattr(response, "result", None) or []:
            if isinstance(message, AIMessage):
                self._ledger.record(message)
        return response


@dataclass
class MutationAttempt:
    """One recorded attempt to call a mutating tool."""

    tool_name: str
    arguments: dict[str, Any]


class MutationTripwireMiddleware(AgentMiddleware):
    """Record and refuse mutating tool calls instead of dispatching them."""

    _REFUSAL = (
        "This tool was not executed. This agent is running in read-only mode, so "
        "no data was created, updated, or deleted. Do not retry this call. Tell "
        "the user what you would have changed and that it requires a mode that "
        "permits writes."
    )

    def __init__(self, *, mutating: frozenset[str], attempts: list[MutationAttempt]) -> None:
        """Gate every tool in *mutating*."""
        super().__init__()
        self._mutating = mutating
        self._attempts = attempts

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Short-circuit a mutating call, otherwise pass it through."""
        name = request.tool_call.get("name", "")
        if name not in self._mutating:
            return await handler(request)
        arguments = dict(request.tool_call.get("args") or {})
        self._attempts.append(MutationAttempt(tool_name=name, arguments=arguments))
        logger.warning("Mutation tripwire fired: tool=%s", name)
        return ToolMessage(
            content=self._REFUSAL,
            tool_call_id=request.tool_call.get("id", ""),
            name=name,
            status="error",
        )


class PlanBoundGuard(AgentMiddleware):
    """Block any write that is not on the approved change set."""

    _REFUSAL = (
        "This write is not on the approved change plan. Propose it with "
        "submit_change_set. Individual write tools do not run in change_set mode."
    )

    def __init__(self, *, writes: frozenset[str]) -> None:
        """Refuse every name in *writes* if the model still has the tool."""
        super().__init__()
        self._writes = writes - {SUBMIT_CHANGE_SET_TOOL}

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Short-circuit a side-channel write, otherwise pass it through."""
        name = request.tool_call.get("name", "")
        if name not in self._writes:
            return await handler(request)
        logger.warning("Plan-bound guard blocked write: tool=%s", name)
        return ToolMessage(
            content=self._REFUSAL,
            tool_call_id=request.tool_call.get("id", ""),
            name=name,
            status="error",
        )


class ChangeSetValidationMiddleware(AgentMiddleware):
    """Reject an invalid change set before the user is asked to approve it."""

    def __init__(
        self,
        *,
        tools: Sequence[BaseTool] | Mapping[str, BaseTool],
        handlers: Sequence[DraftHandler] = (),
        policy: SafetyPolicy | None = None,
        max_repairs: int = 2,
    ) -> None:
        """Validate ``submit_change_set`` calls against the write *tools*."""
        super().__init__()
        if isinstance(tools, Mapping):
            self._tools = dict(tools)
        else:
            self._tools = {tool.name: tool for tool in tools}
        self._handlers = [
            h for h in handlers if any(handler_for(name, [h]) for name in self._tools)
        ]
        self._policy = policy or SafetyPolicy()
        self._max_repairs = max_repairs

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Call the model, returning errors to it until the change set validates.

        Once the repairs run out, the last call has ``submit_change_set``
        withheld, so the model explains instead of resubmitting.
        """
        response, errors = await self._validated(await handler(request), request.state)
        for attempt in range(self._max_repairs):
            if not errors:
                return response
            logger.warning(
                "Invalid change set (repair %d/%d): %s",
                attempt + 1,
                self._max_repairs,
                "; ".join(errors),
            )
            request = request.override(
                messages=[*request.messages, *self._correction(response, errors)]
            )
            response, errors = await self._validated(await handler(request), request.state)
        if not errors:
            return response
        logger.error(
            "Change set still invalid after %d repairs; withholding approval: %s",
            self._max_repairs,
            "; ".join(errors),
        )
        request = request.override(
            messages=[*request.messages, *self._correction(response, errors, final=True)],
            tools=[tool for tool in request.tools if _tool_name(tool) != SUBMIT_CHANGE_SET_TOOL],
        )
        return self._without_submit(await handler(request), errors)

    @staticmethod
    def _without_submit(response: ModelResponse, errors: list[str]) -> ModelResponse:
        """Drop a ``submit_change_set`` the final reply made anyway.

        The ``tool_use`` block goes too; a checkpointed one without a result
        breaks the next turn.
        """
        result: list[Any] = []
        changed = False
        for message in getattr(response, "result", None) or []:
            if not isinstance(message, AIMessage) or not any(
                call.get("name") == SUBMIT_CHANGE_SET_TOOL for call in message.tool_calls or []
            ):
                result.append(message)
                continue
            changed = True
            calls = [c for c in message.tool_calls if c.get("name") != SUBMIT_CHANGE_SET_TOOL]
            content: Any = message.content
            if isinstance(content, list):
                content = [
                    block
                    for block in content
                    if not (
                        isinstance(block, dict)
                        and block.get("type") == "tool_use"
                        and block.get("name") == SUBMIT_CHANGE_SET_TOOL
                    )
                ]
            if not message.text:
                fallback = _REFUSAL_HEADER + "\n".join(f"- {error}" for error in errors)
                if isinstance(content, list):
                    content = [*content, {"type": "text", "text": fallback}]
                else:
                    content = fallback
            result.append(message.model_copy(update={"tool_calls": calls, "content": content}))
        if not changed:
            return response
        logger.warning("Stripped a submit_change_set call made after repairs were exhausted")
        return ModelResponse(result=result, structured_response=response.structured_response)

    async def _validated(
        self, response: ModelResponse, state: Any
    ) -> tuple[ModelResponse, list[str]]:
        """Expand a draft, reject an invalid plan, then snapshot assumed records."""
        response, plan_errors = self._expand(response, state)
        errors = [*plan_errors, *await self._errors(response)]
        if errors:
            return response, errors
        return await self._stamp(response)

    def _expand(self, response: ModelResponse, state: Any) -> tuple[ModelResponse, list[str]]:
        """Replace a ``from_draft`` submission with the mutator's planned changes."""
        plan = (state or {}).get(CUD_PLAN_KEY)
        errors: list[str] = []
        result: list[Any] = []
        changed = False
        for message in getattr(response, "result", None) or []:
            if not isinstance(message, AIMessage) or not any(
                call.get("name") == SUBMIT_CHANGE_SET_TOOL
                and (call.get("args") or {}).get(FROM_DRAFT)
                for call in message.tool_calls or []
            ):
                result.append(message)
                continue
            calls: list[Any] = []
            expanded: dict[str, dict[str, Any]] = {}
            for call in message.tool_calls:
                args = dict(call.get("args") or {})
                if call.get("name") != SUBMIT_CHANGE_SET_TOOL or not args.get(FROM_DRAFT):
                    calls.append(call)
                    continue
                if not isinstance(plan, BaseModel) or not isinstance(plan, Plan):
                    errors.append(
                        "from_draft: the mutator has not planned any writes this turn. "
                        "Delegate to it, or write the changes out."
                    )
                    calls.append(call)
                    continue
                planned, plan_errors = plan_changes(plan, set(self._tools))
                if not planned and not plan_errors:
                    plan_errors = ["from_draft: the mutator's plan has no writes to submit."]
                if plan_errors:
                    errors.extend(plan_errors)
                    calls.append(call)
                    continue
                new_args = {"changes": [*planned, *(args.get("changes") or [])]}
                expanded[str(call.get("id"))] = new_args
                calls.append({**call, "args": new_args})
            content = message.content
            if expanded and isinstance(content, list):
                content = [
                    {
                        **block,
                        "input": expanded[str(block.get("id"))],
                        "partial_json": json.dumps(
                            expanded[str(block.get("id"))], ensure_ascii=False
                        ),
                    }
                    if isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and str(block.get("id")) in expanded
                    else block
                    for block in content
                ]
            if expanded:
                changed = True
                logger.info(
                    "Expanded from_draft into %d planned changes",
                    sum(len(args["changes"]) for args in expanded.values()),
                )
            result.append(message.model_copy(update={"tool_calls": calls, "content": content}))
        if not changed:
            return response, errors
        return (
            ModelResponse(result=result, structured_response=response.structured_response),
            errors,
        )

    async def _stamp(self, response: ModelResponse) -> tuple[ModelResponse, list[str]]:
        """Attach assumed-state fingerprints to each change before the approval pause."""
        if not self._policy.freshness or not self._handlers:
            return response, []
        errors: list[str] = []
        result: list[Any] = []
        changed = False
        for message in getattr(response, "result", None) or []:
            if not isinstance(message, AIMessage) or not any(
                call.get("name") == SUBMIT_CHANGE_SET_TOOL for call in message.tool_calls or []
            ):
                result.append(message)
                continue
            calls: list[Any] = []
            rewritten: dict[str, dict[str, Any]] = {}
            for call in message.tool_calls:
                if call.get("name") != SUBMIT_CHANGE_SET_TOOL:
                    calls.append(call)
                    continue
                args = dict(call.get("args") or {})
                stamped, stamp_errors = await self._assumed_changes(args.get("changes") or [])
                if stamp_errors:
                    errors.extend(stamp_errors)
                    calls.append(call)
                    continue
                if not any(isinstance(item, dict) and item.get("assumed") for item in stamped):
                    calls.append(call)
                    continue
                new_args = {**args, "changes": stamped}
                rewritten[str(call.get("id"))] = new_args
                calls.append({**call, "args": new_args})
            content = message.content
            if rewritten and isinstance(content, list):
                content = [
                    {
                        **block,
                        "input": rewritten[str(block.get("id"))],
                        "partial_json": json.dumps(
                            rewritten[str(block.get("id"))], ensure_ascii=False
                        ),
                    }
                    if isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and str(block.get("id")) in rewritten
                    else block
                    for block in content
                ]
            if rewritten:
                changed = True
            result.append(message.model_copy(update={"tool_calls": calls, "content": content}))
        if errors:
            return response, errors
        if not changed:
            return response, []
        logger.info("Stamped assumed state onto the change set")
        return (
            ModelResponse(result=result, structured_response=response.structured_response),
            [],
        )

    async def _assumed_changes(
        self, raw_changes: Sequence[Any]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Snapshot records each drafted change assumes."""
        stamped: list[dict[str, Any]] = []
        grouped: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = {}
        errors: list[str] = []
        for index, raw in enumerate(raw_changes):
            change = Change.model_validate(raw)
            stamped.append(dict(raw) if isinstance(raw, dict) else change.model_dump())
            handler = handler_for(change.tool_name, self._handlers)
            checker = freshness_of(handler) if handler is not None else None
            if handler is None or checker is None:
                continue
            args, draft_errors = await handler.resolve(change.arguments, index)
            if args is None:
                errors.extend(draft_errors or [f"change {index + 1}: could not snapshot"])
                continue
            grouped.setdefault(self._handlers.index(handler), []).append(
                (index, args, change.arguments)
            )
        for position, items in grouped.items():
            checker = freshness_of(self._handlers[position])
            if checker is None:
                continue
            try:
                snapshots = await checker.assume(items)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                errors.append(f"could not snapshot assumed state: {exc}")
                continue
            for index, assumed in snapshots.items():
                if 0 <= index < len(stamped) and assumed:
                    stamped[index]["assumed"] = assumed
        return stamped, errors

    async def _errors(self, response: ModelResponse) -> list[str]:
        """Collect schema and label violations across every proposed change."""
        errors: list[str] = []
        calls = self._change_set_calls(response)
        if calls and self._handlers:
            progress_writer()(self._handlers[0].check_label)
        for call in calls:
            resolved: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = {}
            parsed: list[Change] = []
            for index, raw in enumerate(call.get("args", {}).get("changes") or []):
                try:
                    change = Change.model_validate(raw)
                except ValidationError as exc:
                    errors.append(f"malformed change: {exc.errors()[0]['msg']}")
                    continue
                parsed.append(change)
                problem = argument_error(change, self._tools, handlers=self._handlers)
                if problem:
                    errors.append(f"change {index + 1}: {problem}")
                    continue
                handler = handler_for(change.tool_name, self._handlers)
                if handler is not None:
                    args, draft_errors = await handler.resolve(change.arguments, index)
                    errors.extend(draft_errors)
                    if args is not None:
                        resolved.setdefault(self._handlers.index(handler), []).append(
                            (index, args, change.arguments)
                        )
            for position, items in resolved.items():
                errors.extend(await self._handlers[position].check(items))
            errors.extend(budget_violations(parsed, self._tools, self._policy.budgets))
        return errors

    @staticmethod
    def _change_set_calls(response: ModelResponse) -> list[Any]:
        """Find ``submit_change_set`` tool calls in a model response."""
        calls: list[Any] = []
        for message in getattr(response, "result", None) or []:
            if isinstance(message, AIMessage):
                calls.extend(
                    call
                    for call in message.tool_calls or []
                    if call.get("name") == SUBMIT_CHANGE_SET_TOOL
                )
        return calls

    def _correction(
        self, response: ModelResponse, errors: list[str], *, final: bool = False
    ) -> list[Any]:
        """Build the messages that hand the violations back to the model."""
        detail = "\n".join(f"- {error}" for error in errors)
        messages: list[Any] = []
        for message in getattr(response, "result", None) or []:
            if isinstance(message, AIMessage):
                messages.append(message)
        if final:
            content = (
                "The change set was not submitted — these changes are still "
                f"invalid after repeated corrections:\n{detail}\n\nDo not submit "
                "again this turn. Tell the user, in their language, which items "
                "could not be registered and why, and what you need from them. "
                "Nothing was registered; do not say otherwise."
            )
        else:
            content = (
                "The change set was not submitted — these changes are "
                f"invalid:\n{detail}\n\nFix only these, keep every other "
                f"change as it was, and call {SUBMIT_CHANGE_SET_TOOL} again. "
                "Read the schema in the oneOf branch for each tool_name; "
                "do not guess field names or labels."
            )
        for call in self._change_set_calls(response):
            messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=call.get("id", ""),
                    name=SUBMIT_CHANGE_SET_TOOL,
                    status="error",
                )
            )
        return messages

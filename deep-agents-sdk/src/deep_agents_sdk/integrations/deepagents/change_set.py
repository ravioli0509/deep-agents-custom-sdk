"""The ``submit_change_set`` tool: one approval, then the batch runs in order."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema import ValidationError as JsonSchemaValidationError
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.json_schema import dereference_refs
from langgraph.types import Command

from deep_agents_sdk.integrations.deepagents.progress import progress_writer
from deep_agents_sdk.integrations.deepagents.safety import budget_violations
from deep_agents_sdk.integrations.mcp.context import mcp_router
from deep_agents_sdk.integrations.mcp.errors import MCPClientError, MCPUnavailableError
from deep_agents_sdk.integrations.mcp.tools import tool_json_schema
from deep_agents_sdk.models import (
    COMMITTED_WRITES_KEY,
    Change,
    ChangeOutcome,
    ChangeSetResult,
    SafetyPolicy,
)
from deep_agents_sdk.plugin import DraftHandler, ProgressLabels, freshness_of, handler_for
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

SUBMIT_CHANGE_SET_TOOL = "submit_change_set"

_DESCRIPTION = """Propose every change you intend to make, as one batch, and apply them.

This is the ONLY way to modify data. Individual write tools are not available
to you.

Call this once, with the complete set of changes. Do not call it repeatedly to
apply changes one at a time — the user reviews the whole batch in a single
approval, and splitting it means they approve later changes only after earlier
ones have already taken effect.

Every argument must be fully resolved before you call this: real identifiers
read from the user's data, not placeholders. What you submit is exactly what
executes — nothing is re-derived afterwards.

If anything is still ambiguous, do not call this. Call ask_user instead."""

_PLAN_NOTE = """

When the mutator drafted this turn's writes, submit them by reference: set
from_draft to true and leave changes empty. Do not retype the plan. The plan
is expanded into its changes before the user sees the approval card."""

FROM_DRAFT = "from_draft"

# Prefix for a write that was sent and then lost its connection.
_UNCERTAIN = "UNCERTAIN: "
_UNCERTAIN_AGAIN = (
    "An earlier attempt at this exact change timed out or lost its connection "
    "and may already have been registered. It was not sent again. Check "
    "whether it was registered and ask the user before retrying."
)


# Report write progress every this many changes.
_PROGRESS_STEP = 5

_HALT_REASON = {
    "failed": "an earlier change failed",
    "uncertain": "an earlier change had an uncertain outcome",
    "stale": "an earlier change saw stale data",
}

_HALT_STATUSES = frozenset({"failed", "uncertain", "stale"})


def _record_id(result: str) -> str:
    """Pull the created record's id out of a write result, when it has one."""
    try:
        payload = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    wrapped = [payload.get("data"), payload.get("result"), *payload.values()]
    for inner in wrapped:
        if isinstance(inner, dict) and inner.get("id"):
            return str(inner["id"])
    return str(payload.get("id") or "")


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve ``$ref``s so the schema still works once nested under ``arguments``.

    A tool's ``#/$defs/...`` references point at its own root. Placed inside the
    change-set schema they would point at nothing, so they are inlined here.
    """
    if "$ref" not in str(schema):
        return schema
    return dereference_refs(schema)


def _branch_schema(tool: BaseTool, handlers: Sequence[DraftHandler]) -> dict[str, Any]:
    """Return the argument schema the model writes for *tool*."""
    handler = handler_for(tool.name, handlers)
    if handler is not None:
        return _inline_refs(handler.schema)
    return _inline_refs(tool_json_schema(tool) or {"type": "object"})


def _args_schema(
    writes: Sequence[BaseTool],
    *,
    handlers: Sequence[DraftHandler] = (),
    plan: bool = False,
) -> dict[str, Any]:
    """Build the tool's JSON Schema, naming the writes that are permitted."""
    ordered = sorted(writes, key=lambda tool: tool.name)
    names = [tool.name for tool in ordered]
    branches = [
        {
            "properties": {
                "tool_name": {"const": tool.name},
                "arguments": _branch_schema(tool, handlers),
            }
        }
        for tool in ordered
    ]
    schema = {
        "type": "object",
        "properties": {
            "changes": {
                "type": "array",
                "minItems": 1,
                "description": "Every change to apply, in the order they should run.",
                "items": {
                    "type": "object",
                    "required": ["tool_name", "arguments"],
                    "properties": {
                        "tool_name": {
                            "type": "string",
                            "enum": names,
                            "description": "Which write to perform.",
                        },
                        "arguments": {
                            "type": "object",
                            "description": (
                                "Fully resolved arguments for that tool, matching "
                                "the schema in the oneOf branch for its tool_name."
                            ),
                        },
                        "purpose": {
                            "type": "string",
                            "description": (
                                "One sentence in the user's language describing "
                                "the effect, shown on the approval card."
                                + "".join(handler.purpose_note for handler in handlers)
                            ),
                        },
                    },
                    "oneOf": branches,
                },
            }
        },
        "required": ["changes"],
    }
    if plan:
        schema["properties"][FROM_DRAFT] = {
            "type": "boolean",
            "description": (
                "true submits every write the mutator planned this turn, as "
                "planned. Leave changes empty unless correcting the plan, in "
                "which case write every change out and leave this false."
            ),
        }
        schema["required"] = []
    return schema


def argument_error(
    change: Change,
    tools: Mapping[str, BaseTool],
    *,
    handlers: Sequence[DraftHandler] = (),
) -> str | None:
    """Check one change's arguments against the schema the model writes to."""
    tool = tools.get(change.tool_name)
    if tool is None:
        return f"{change.tool_name!r} is not an available write tool."
    handler = handler_for(change.tool_name, handlers)
    schema = handler.schema if handler is not None else tool_json_schema(tool)
    if not schema:
        return None
    try:
        Draft202012Validator(schema).validate(change.arguments)
    except JsonSchemaValidationError as exc:
        location = "/".join(str(part) for part in exc.absolute_path)
        where = f" at {location}" if location else ""
        return f"{change.tool_name}{where}: {exc.message}"
    return None


async def _dispatch(tool: BaseTool, arguments: dict[str, Any]) -> str:
    """Send one write.

    An MCP tool goes straight to its server through the router, so a failure
    raises ``MCPClientError`` and is recorded as failed or uncertain. Calling
    the wrapped tool would turn the failure into an ordinary text result.
    """
    product = ((tool.metadata or {}).get("mcp") or {}).get("product")
    if product and "__" in tool.name:
        server_name = tool.name.split("__", 1)[1]
        return await mcp_router().invoke(product, server_name, arguments)
    result = await tool.ainvoke(arguments)
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)


def _ledger_keys(changes: Sequence[Change]) -> list[str]:
    """One ledger key per change; repeats of an identical change within a submission differ.

    Resubmitting the same change set still replays every write, but two writes that are
    intentionally identical in one submission are not mistaken for each other.
    """
    seen: Counter[str] = Counter()
    keys: list[str] = []
    for change in changes:
        fingerprint = change.fingerprint()
        keys.append(fingerprint if seen[fingerprint] == 0 else f"{fingerprint}#{seen[fingerprint]}")
        seen[fingerprint] += 1
    return keys


async def _apply(
    change: Change,
    tools: Mapping[str, BaseTool],
    ledger: dict[str, str],
    handlers: Sequence[DraftHandler] = (),
    index: int = 0,
    policy: SafetyPolicy | None = None,
    ledger_key: str | None = None,
) -> ChangeOutcome:
    """Dispatch one approved change, or replay it from the ledger.

    *ledger_key* identifies this write in the ledger; it defaults to the change's fingerprint.
    """
    policy = policy or SafetyPolicy()
    tool = tools.get(change.tool_name)
    if tool is None:
        return ChangeOutcome(
            tool_name=change.tool_name,
            status="skipped",
            detail="not an available write tool",
        )

    invalid = argument_error(change, tools, handlers=handlers)
    if invalid:
        logger.error("Change rejected before dispatch: %s", invalid)
        return ChangeOutcome(tool_name=change.tool_name, status="failed", detail=invalid)

    fingerprint = ledger_key or change.fingerprint()
    if ledger.get(fingerprint, "").startswith(_UNCERTAIN):
        logger.warning("Refusing to resend an uncertain write: %s", change.tool_name)
        return ChangeOutcome(tool_name=change.tool_name, status="skipped", detail=_UNCERTAIN_AGAIN)
    if fingerprint in ledger:
        logger.info("Replaying committed write: %s (%s)", change.tool_name, fingerprint)
        return ChangeOutcome(
            tool_name=change.tool_name, status="replayed", detail=ledger[fingerprint]
        )

    arguments = change.arguments
    handler = handler_for(change.tool_name, handlers)
    if handler is not None:
        resolved, errors = await handler.resolve(change.arguments, index)
        if resolved is None:
            detail = "; ".join(errors)
            logger.error("Draft did not resolve: %s", detail)
            return ChangeOutcome(tool_name=change.tool_name, status="failed", detail=detail)
        invalid = argument_error(change.model_copy(update={"arguments": resolved}), tools)
        if invalid:
            logger.error("Resolved draft rejected before dispatch: %s", invalid)
            return ChangeOutcome(tool_name=change.tool_name, status="failed", detail=invalid)
        arguments = resolved

    checker = freshness_of(handler) if handler is not None else None
    if policy.freshness and checker is not None and change.assumed:
        reason = await checker.stale(change.assumed, arguments, change.arguments, index)
        if reason:
            logger.warning("Change stale, not sent: %s — %s", change.tool_name, reason)
            return ChangeOutcome(tool_name=change.tool_name, status="stale", detail=reason)

    try:
        result = await _dispatch(tool, arguments)
    except MCPClientError as exc:
        body = str(exc.details.get("body") or "").strip()
        detail = f"{exc.message}: {body}" if body else exc.message
        if isinstance(exc, MCPUnavailableError):
            ledger[fingerprint] = f"{_UNCERTAIN}{detail}"
            logger.error("Change outcome uncertain: %s — %s", change.tool_name, detail)
            return ChangeOutcome(tool_name=change.tool_name, status="uncertain", detail=detail)
        logger.error("Change failed: %s — %s", change.tool_name, detail)
        return ChangeOutcome(tool_name=change.tool_name, status="failed", detail=detail)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        detail = str(exc)
        logger.error("Change failed: %s — %s", change.tool_name, detail)
        return ChangeOutcome(tool_name=change.tool_name, status="failed", detail=detail)

    ledger[fingerprint] = result
    logger.info("Change applied: %s (%s)", change.tool_name, fingerprint)
    return ChangeOutcome(
        tool_name=change.tool_name,
        status="applied",
        detail=result,
        record_id=_record_id(result),
    )


async def _verify(
    parsed: list[Change],
    outcomes: list[ChangeOutcome],
    handlers: Sequence[DraftHandler],
) -> tuple[list[ChangeOutcome], str]:
    """Read back every drafted record this change set created and mark it verified."""
    updated = list(outcomes)
    created: dict[int, list[tuple[int, dict[str, Any], str]]] = {}
    for index, (change, outcome) in enumerate(zip(parsed, outcomes, strict=False)):
        handler = handler_for(change.tool_name, handlers)
        if outcome.status != "applied" or handler is None:
            continue
        if not outcome.record_id:
            updated[index] = outcome.model_copy(update={"verified": False})
            continue
        created.setdefault(handlers.index(handler), []).append(
            (index, change.arguments, outcome.record_id)
        )
    notes: list[str] = []
    for position, items in created.items():
        found, note = await handlers[position].verify(items)
        if note:
            notes.append(note)
        for index, _, record_id in items:
            updated[index] = updated[index].model_copy(update={"verified": record_id in found})
    return updated, "; ".join(notes)


def change_set_tool(
    writes: Sequence[BaseTool],
    handlers: Sequence[DraftHandler] = (),
    *,
    plan: bool = False,
    policy: SafetyPolicy | None = None,
    labels: ProgressLabels | None = None,
) -> BaseTool:
    """Build the ``submit_change_set`` tool over the write tools."""
    labels = labels or ProgressLabels()
    tools = {tool.name: tool for tool in writes}
    handlers = [h for h in handlers if any(handler_for(name, [h]) for name in tools)]
    schema = _args_schema(list(tools.values()), handlers=handlers, plan=plan)
    policy = policy or SafetyPolicy()
    logger.info(
        "submit_change_set: %d write tools, %d chars of schema",
        len(tools),
        len(json.dumps(schema)),
    )

    async def submit(
        runtime: ToolRuntime,
        changes: list[dict[str, Any]] | None = None,
        from_draft: bool = False,
    ) -> Command:
        if from_draft or not changes:
            detail = (
                "from_draft was not expanded into changes before approval; nothing was run."
                if from_draft
                else "no changes were submitted; nothing was run."
            )
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            detail,
                            tool_call_id=runtime.tool_call_id or "",
                            name=SUBMIT_CHANGE_SET_TOOL,
                            status="error",
                        )
                    ]
                }
            )
        parsed = [Change.model_validate(item) for item in changes]
        over_budget = budget_violations(parsed, tools, policy.budgets)
        if over_budget:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            "; ".join(over_budget),
                            tool_call_id=runtime.tool_call_id or "",
                            name=SUBMIT_CHANGE_SET_TOOL,
                            status="error",
                        )
                    ]
                }
            )
        ledger = dict(runtime.state.get(COMMITTED_WRITES_KEY) or {})
        outcomes: list[ChangeOutcome] = []
        report = progress_writer()
        if policy.freshness and any(change.assumed for change in parsed):
            report(labels.checking_latest)

        keys = _ledger_keys(parsed)
        for index, change in enumerate(parsed):
            if index % _PROGRESS_STEP == 0:
                report(labels.registering.format(done=index + 1, total=len(parsed)))
            outcome = await _apply(
                change,
                tools,
                ledger,
                handlers,
                index,
                policy=policy,
                ledger_key=keys[index],
            )
            outcomes.append(outcome)
            if outcome.status not in _HALT_STATUSES:
                continue
            logger.warning("Halting change set after %s was %s", change.tool_name, outcome.status)
            outcomes.extend(
                ChangeOutcome(
                    tool_name=later.tool_name,
                    status="skipped",
                    detail=_HALT_REASON[outcome.status],
                )
                for later in parsed[index + 1 :]
            )
            break

        note = ""
        if handlers:
            report(labels.verifying)
            outcomes, note = await _verify(parsed, outcomes, handlers)
        result = ChangeSetResult(outcomes=outcomes, verification=note)
        logger.info(
            "Change set complete: applied=%d unverified=%d failed=%d "
            "uncertain=%d stale=%d total=%d",
            result.applied,
            result.unverified,
            result.failed,
            result.uncertain,
            result.stale,
            len(result.outcomes),
        )
        return Command(
            update={
                COMMITTED_WRITES_KEY: ledger,
                "messages": [
                    ToolMessage(
                        result.model_dump_json(),
                        tool_call_id=runtime.tool_call_id or "",
                        name=SUBMIT_CHANGE_SET_TOOL,
                        status="error"
                        if result.failed or result.uncertain or result.stale
                        else "success",
                    )
                ],
            }
        )

    return StructuredTool.from_function(
        coroutine=submit,
        name=SUBMIT_CHANGE_SET_TOOL,
        description=(
            _DESCRIPTION
            + "".join(handler.note for handler in handlers)
            + (_PLAN_NOTE if plan else "")
        ),
        args_schema=schema,
        infer_schema=False,
    )

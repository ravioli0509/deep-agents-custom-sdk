"""Enforce plan budgets and write classification in code, not in the prompt."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from langchain_core.tools import BaseTool

from deep_agents_sdk.integrations.mcp.tools import tool_operation_kind
from deep_agents_sdk.models import Change, OperationKind, PlanBudget

_KIND_BUDGET = {
    OperationKind.CREATE: "max_creates",
    OperationKind.UPDATE: "max_updates",
    OperationKind.DELETE: "max_deletes",
}


def write_kind(tool_name: str, tools: Mapping[str, BaseTool]) -> OperationKind | None:
    """Classify one write for budget counting; ``None`` for an unknown tool."""
    tool = tools.get(tool_name)
    if tool is None:
        return None
    # A tool on the write surface is never counted as a read.
    kind = tool_operation_kind(tool)
    return OperationKind.CREATE if kind is OperationKind.READ else kind


def budget_violations(
    changes: Sequence[Change],
    tools: Mapping[str, BaseTool],
    budget: PlanBudget | None = None,
) -> list[str]:
    """Return why *changes* exceed *budget*, or empty if they do not."""
    if budget is None:
        return []
    counts = dict.fromkeys(_KIND_BUDGET, 0)
    for change in changes:
        kind = write_kind(change.tool_name, tools)
        if kind is not None and kind in counts:
            counts[kind] += 1
    errors: list[str] = []
    if budget.max_changes is not None and len(changes) > budget.max_changes:
        errors.append(f"plan exceeds max_changes ({budget.max_changes}): {len(changes)}")
    for kind, field in _KIND_BUDGET.items():
        cap = getattr(budget, field)
        if cap is not None and counts[kind] > cap:
            errors.append(f"plan exceeds {field} ({cap}): {counts[kind]} {kind.value}")
    return errors

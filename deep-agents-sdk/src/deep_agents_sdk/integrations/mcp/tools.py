"""Adapt MCP tools into LangChain tools the Deep Agent can call."""

from __future__ import annotations

import json
from collections.abc import Callable, Coroutine, Sequence
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mcp.types import Tool

from deep_agents_sdk.integrations.mcp.context import mcp_router
from deep_agents_sdk.integrations.mcp.errors import MCPClientError
from deep_agents_sdk.models import OperationKind, UnknownToolMode
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_EMPTY_OBJECT_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


def _normalize_mcp_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Keep open object arguments open during provider schema conversion.

    Matches ``langchain.mcp.tools._normalize_mcp_schema``.
    """
    normalized = dict(schema)
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return normalized
    normalized["properties"] = dict(properties)
    for name, value in properties.items():
        if not isinstance(value, dict):
            continue
        types = value.get("type")
        is_object = types == "object" or (isinstance(types, list) and "object" in types)
        if (
            is_object
            and not value.get("properties")
            and "additionalProperties" not in value
            and "unevaluatedProperties" not in value
        ):
            normalized["properties"][name] = {**value, "additionalProperties": True}
    return normalized


def _langchain_mcp_metadata(
    tool: Tool,
    *,
    product: str,
    declared_read_only: bool = False,
) -> dict[str, Any]:
    """MCP provenance in the shape ``langchain.mcp.as_langchain_tool`` uses."""
    tool_meta: dict[str, Any] = {}
    if tool.annotations is not None:
        tool_meta["annotations"] = tool.annotations.model_dump(exclude_none=True)
    annotations = tool_meta.get("annotations") or {}
    if declared_read_only and annotations.get("read_only_hint") is None:
        # The server gave no hint; the agent's config vouches for this tool.
        tool_meta["annotations"] = {**annotations, "read_only_hint": True}
        tool_meta["read_only_declared_by"] = "config"
    if tool.meta is not None:
        tool_meta["_meta"] = tool.meta
    if tool.title:
        tool_meta["title"] = tool.title
    mcp: dict[str, Any] = {"product": product}
    if tool_meta:
        mcp["tool"] = tool_meta
    return {"mcp": mcp}


def _langchain_caller(
    product: str, server_name: str, visible_name: str
) -> Callable[..., Coroutine[Any, Any, str]]:
    """Build the coroutine that dispatches a tool through the request router."""

    async def call(**arguments: Any) -> str:
        try:
            return await mcp_router().invoke(product, server_name, arguments)
        except MCPClientError as exc:
            logger.warning("MCP call failed: tool=%s error=%s", visible_name, exc.message)
            return f"ERROR calling {visible_name}: {exc.message}"

    call.__name__ = visible_name
    return call


def langchain_mcp_tool(
    tool: Tool,
    *,
    product: str,
    declared_read_only: bool = False,
) -> StructuredTool:
    """Wrap an MCP tool as a LangChain ``StructuredTool``, the Deep Agents shape.

    *declared_read_only* marks a tool the agent's config lists in
    ``read_only_tools``; it counts only when the server gave no hint itself.
    """
    visible_name = f"{product}__{tool.name}"
    schema = dict(tool.input_schema or {}) or dict(_EMPTY_OBJECT_SCHEMA)
    if schema.get("type") not in (None, "object"):
        logger.warning(
            "MCP tool %s has a non-object inputSchema (%s); exposing it as-is",
            visible_name,
            schema.get("type"),
        )
    return StructuredTool.from_function(
        coroutine=_langchain_caller(product, tool.name, visible_name),
        name=visible_name,
        description=tool.description or "",
        args_schema=_normalize_mcp_schema(schema),
        infer_schema=False,
        metadata=_langchain_mcp_metadata(
            tool,
            product=product,
            declared_read_only=declared_read_only,
        ),
    )


def _annotations(tool: BaseTool) -> dict[str, Any]:
    """The MCP annotations recorded on a wrapped tool."""
    mcp = (tool.metadata or {}).get("mcp") or {}
    return dict((mcp.get("tool") or {}).get("annotations") or {})


def langchain_tool_is_read_only(
    tool: BaseTool, *, unknown_tools: UnknownToolMode = "write"
) -> bool:
    """Whether an MCP tool may run without approval.

    ``readOnlyHint`` decides, whether the server sent it or the server's
    ``read_only_tools`` config declared it. A missing hint follows
    ``unknown_tools``: the default ``write`` is fail-closed.
    """
    hint = _annotations(tool).get("read_only_hint")
    if hint is True:
        return True
    if hint is False:
        return False
    return unknown_tools == "read"


def tool_operation_kind(
    tool: BaseTool, *, unknown_tools: UnknownToolMode = "write"
) -> OperationKind:
    """Classify a tool from its MCP annotations, for the gate and plan budgets.

    Read-only is a read. Otherwise ``idempotentHint`` is an update,
    ``destructiveHint`` a delete, and any other write a create. Servers apply
    these hints loosely (Notion marks every write destructive), so the kinds
    only count toward plan budgets; they never remove a tool.
    """
    if langchain_tool_is_read_only(tool, unknown_tools=unknown_tools):
        return OperationKind.READ
    annotations = _annotations(tool)
    if annotations.get("idempotent_hint") is True:
        return OperationKind.UPDATE
    if annotations.get("destructive_hint") is True:
        return OperationKind.DELETE
    return OperationKind.CREATE


def langchain_tool_display_name(tool: BaseTool) -> str | None:
    """Human-facing label from MCP ``title`` / annotations, if present."""
    mcp = (tool.metadata or {}).get("mcp") or {}
    tool_meta = mcp.get("tool") or {}
    title = tool_meta.get("title")
    if title:
        return str(title)
    annotations = tool_meta.get("annotations") or {}
    annotated = annotations.get("title")
    return str(annotated) if annotated else None


def tool_json_schema(tool: BaseTool) -> dict[str, Any]:
    """JSON Schema for a LangChain tool's arguments."""
    schema = getattr(tool, "args_schema", None)
    if isinstance(schema, dict):
        return dict(schema)
    dump = getattr(schema, "model_json_schema", None)
    if callable(dump):
        dumped = dump()
        if isinstance(dumped, dict):
            return dumped
    args = getattr(tool, "args", None)
    if isinstance(args, dict):
        return {"type": "object", "properties": dict(args)}
    return dict(_EMPTY_OBJECT_SCHEMA)


def tool_catalog_text(tools: Sequence[BaseTool]) -> str:
    """Render the write-tool catalog as prompt text."""
    if not tools:
        return "(no tools available)"
    lines: list[str] = []
    for tool in tools:
        schema = tool_json_schema(tool)
        required = schema.get("required") or []
        required_text = ", ".join(str(name) for name in required) if required else "none"
        summary = " ".join((tool.description or "").split())[:200]
        entry = f"- {tool.name} [WRITE] required: {required_text}\n    {summary}"
        if schema:
            entry += f"\n    schema: {json.dumps(schema, ensure_ascii=False, sort_keys=True)}"
        lines.append(entry)
    catalog = "\n".join(lines)
    logger.info("Tool catalog for subagents: %d tools, %d chars", len(tools), len(catalog))
    return catalog

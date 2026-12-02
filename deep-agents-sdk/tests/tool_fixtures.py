"""Build third-party MCP tools for tests, classified by standard MCP annotations."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from mcp.types import Tool, ToolAnnotations

from deep_agents_sdk.integrations.mcp.tools import langchain_mcp_tool

_HINTS: dict[str | None, dict[str, bool]] = {
    "read": {"readOnlyHint": True},
    "create": {"readOnlyHint": False},
    "update": {"readOnlyHint": False, "idempotentHint": True},
    "delete": {"readOnlyHint": False, "destructiveHint": True},
    None: {},
}


def mcp_tool(
    name: str,
    kind: str | None = "read",
    *,
    product: str = "inventory",
    description: str = "d",
    schema: dict[str, Any] | None = None,
    title: str | None = None,
) -> StructuredTool:
    """A wrapped MCP tool whose annotations make it *kind*; ``None`` sends no hints."""
    hints = _HINTS[kind]
    return langchain_mcp_tool(
        Tool(
            name=name,
            title=title,
            description=description,
            input_schema=schema or {"type": "object"},
            annotations=ToolAnnotations(**hints) if hints else None,
        ),
        product=product,
    )

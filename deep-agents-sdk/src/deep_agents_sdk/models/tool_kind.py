"""How a tool's calls are classified for the write gate and plan budgets."""

from __future__ import annotations

from enum import StrEnum


class OperationKind(StrEnum):
    """What one tool call does to the data behind it.

    Derived from a tool's MCP annotations (``readOnlyHint``, ``destructiveHint``,
    ``idempotentHint``) and the server's ``read_only_tools`` config.
    """

    READ = "read"
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"


def product_key_from_tool_name(tool_name: str) -> str:
    """Extract the product prefix from a namespaced tool name, ``product__tool``."""
    return tool_name.split("__", 1)[0] if "__" in tool_name else ""

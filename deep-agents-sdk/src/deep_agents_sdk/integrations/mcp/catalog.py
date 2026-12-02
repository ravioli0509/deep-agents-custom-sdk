"""MCP catalog: every configured server's tools, as LangChain tools."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.tools import BaseTool


@dataclass(frozen=True, slots=True)
class McpCatalog:
    """Tools discovered from the configured MCP servers.

    Each server's tools are wrapped as LangChain ``BaseTool`` instances, the
    shape Deep Agents takes, and namespaced ``product__tool``.
    """

    tools: tuple[BaseTool, ...] = ()

    def __bool__(self) -> bool:
        """Whether the catalog has any tool the model can use."""
        return bool(self.tools)

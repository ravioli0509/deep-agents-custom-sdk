"""Product scoping and write classification for the model's tool surface."""

from __future__ import annotations

from collections.abc import Iterable

from langchain_core.tools import BaseTool

from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.mcp.tools import langchain_tool_is_read_only
from deep_agents_sdk.models import UnknownToolMode, product_key_from_tool_name
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


def filter_catalog(catalog: McpCatalog, enabled_products: Iterable[str]) -> McpCatalog:
    """Keep the tools of *enabled_products*.

    Tools a server's ``blocked_tools`` names never reach the catalog at all.
    """
    allowed = set(enabled_products)
    kept = tuple(tool for tool in catalog.tools if product_key_from_tool_name(tool.name) in allowed)
    logger.info("Tool surface: %d of %d tools kept", len(kept), len(catalog.tools))
    return McpCatalog(tools=kept)


def mutating_tool_names(
    tools: Iterable[BaseTool], *, unknown_tools: UnknownToolMode = "write"
) -> frozenset[str]:
    """Return the model-visible names of every tool that is not a read."""
    return frozenset(
        tool.name
        for tool in tools
        if not langchain_tool_is_read_only(tool, unknown_tools=unknown_tools)
    )

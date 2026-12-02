"""MCP transport, routing, and LangChain tool adaptation."""

from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.mcp.client import MCPClient, MCPClientRouter
from deep_agents_sdk.integrations.mcp.context import mcp_router, mcp_router_scope
from deep_agents_sdk.integrations.mcp.errors import (
    MCPAuthRequiredError,
    MCPClientError,
    MCPRoutingError,
    MCPToolError,
    MCPToolNotRegisteredError,
    MCPUnavailableError,
)

__all__ = [
    "MCPAuthRequiredError",
    "MCPClient",
    "MCPClientError",
    "MCPClientRouter",
    "MCPRoutingError",
    "MCPToolError",
    "MCPToolNotRegisteredError",
    "MCPUnavailableError",
    "McpCatalog",
    "mcp_router",
    "mcp_router_scope",
]

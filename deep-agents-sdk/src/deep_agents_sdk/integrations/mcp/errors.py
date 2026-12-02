"""Typed MCP client exceptions."""

from __future__ import annotations

from typing import Any


class MCPClientError(Exception):
    """Base class for every MCP client failure."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        """Store the message and structured diagnostics."""
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class MCPUnavailableError(MCPClientError):
    """Transport is down: connection refused, TCP timeout, or read timeout."""


class MCPAuthRequiredError(MCPClientError):
    """Server returned HTTP 401; the caller's credentials must be refreshed."""


class MCPToolError(MCPClientError):
    """Server accepted the call and returned ``isError``."""


class MCPToolNotRegisteredError(MCPClientError):
    """Requested tool is not served by the routed MCP server."""


class MCPRoutingError(MCPClientError):
    """No MCP server is configured for the requested product."""

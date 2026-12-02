"""Streamable-HTTP MCP client and per-product router."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from fnmatch import fnmatchcase
from typing import Any

# mcp>=1.28 uses httpx2 and rejects httpx clients.
from httpx2 import AsyncClient, Timeout, TimeoutException
from langchain_core.tools import BaseTool
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, Tool

from deep_agents_sdk.cache import cache, default_ttl_seconds
from deep_agents_sdk.config import McpConfig
from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.mcp.errors import (
    MCPAuthRequiredError,
    MCPClientError,
    MCPRoutingError,
    MCPToolError,
    MCPUnavailableError,
)
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


def _mentions_unauthorized(text: str) -> bool:
    """Heuristically detect an HTTP 401 surfaced as transport text."""
    lowered = text.lower()
    return "401" in lowered or "unauthorized" in lowered


def _flatten(exc: BaseException) -> Iterator[BaseException]:
    """Walk an exception and every exception nested inside its groups."""
    yield exc
    for inner in getattr(exc, "exceptions", ()) or ():
        yield from _flatten(inner)


def _tool_result_text(result: CallToolResult) -> str:
    """Join a tool result's text content blocks."""
    parts: list[str] = []
    for block in result.content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


class MCPClient:
    """Streamable-HTTP client for a single MCP server endpoint."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_seconds: int = 30,
        sse_read_timeout_seconds: int = 120,
    ) -> None:
        """Configure a client for one MCP endpoint."""
        self._endpoint = endpoint
        self._headers = dict(headers or {})
        self._timeout = Timeout(timeout_seconds, read=sse_read_timeout_seconds)

    @property
    def endpoint(self) -> str:
        """The MCP URL this client talks to."""
        return self._endpoint

    @property
    def headers(self) -> dict[str, str]:
        """Outbound HTTP headers this client sends."""
        return dict(self._headers)

    @property
    def timeout(self) -> Timeout:
        """Connect/write and SSE read timeouts."""
        return self._timeout

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[ClientSession]:
        """Open an initialised MCP session and close it on exit."""
        in_teardown = False
        try:
            async with AsyncClient(headers=self._headers, timeout=self._timeout) as http_client:
                async with streamable_http_client(
                    self._endpoint, http_client=http_client
                ) as streams:
                    read, write = streams
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        yield session
                        in_teardown = True
        except MCPClientError:
            raise
        except MCPError as exc:
            raise MCPToolError(
                "MCP server rejected the request",
                details={
                    "endpoint": self._endpoint,
                    "failure_kind": "mcp_protocol_error",
                    "exception_message": str(exc),
                },
            ) from exc
        except BaseExceptionGroup as exc:
            if in_teardown:
                # The transport closes its task group after a successful yield.
                logger.warning("MCP teardown error suppressed for %s: %s", self._endpoint, exc)
            else:
                raise self._transport_error(exc) from exc
        except Exception as exc:
            raise self._transport_error(exc) from exc

    def _transport_error(self, exc: BaseException) -> MCPClientError:
        """Classify a transport exception into a typed MCP error."""
        for inner in _flatten(exc):
            if isinstance(inner, MCPError):
                return MCPToolError(
                    "MCP server rejected the request",
                    details={
                        "endpoint": self._endpoint,
                        "failure_kind": "mcp_protocol_error",
                        "exception_message": str(inner),
                    },
                )
            if isinstance(inner, RuntimeError) and "Invalid structured content" in str(inner):
                return MCPToolError(
                    "MCP server returned a payload that violates its own output schema",
                    details={
                        "endpoint": self._endpoint,
                        "failure_kind": "mcp_response_schema_invalid",
                        "exception_message": str(inner),
                    },
                )
        text = str(exc)
        if _mentions_unauthorized(text):
            return MCPAuthRequiredError(
                "MCP authentication required",
                details={"endpoint": self._endpoint, "exc_type": type(exc).__name__},
            )
        kind = (
            "mcp_connection_timeout"
            if isinstance(exc, (TimeoutException, asyncio.TimeoutError))
            else "mcp_connection_failed"
        )
        return MCPUnavailableError(
            f"MCP connection failed for {self._endpoint!r}",
            details={
                "failure_kind": kind,
                "endpoint": self._endpoint,
                "exc_type": type(exc).__name__,
            },
        )

    async def list_tools(self) -> list[Tool]:
        """Fetch the server's tool catalog."""
        async with self._session() as session:
            result = await session.list_tools()
        return list(result.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Invoke one tool and return its text content."""
        async with self._session() as session:
            result = await session.call_tool(name, arguments)
        text = _tool_result_text(result)
        if result.is_error:
            raise MCPToolError(
                f"MCP tool {name!r} returned an error",
                details={"endpoint": self._endpoint, "tool_name": name, "body": text},
            )
        return text


class MCPClientRouter:
    """Routes tool calls to the MCP server that owns the tool's product."""

    cache_scope: str = ""

    def __init__(
        self,
        clients: dict[str, MCPClient],
        *,
        read_only_tools: Mapping[str, Sequence[str]] | None = None,
        blocked_tools: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Build a router over per-product clients."""
        self._clients = dict(clients)
        self._read_only_tools = {
            product: tuple(patterns) for product, patterns in (read_only_tools or {}).items()
        }
        self._blocked_tools = {
            product: tuple(patterns) for product, patterns in (blocked_tools or {}).items()
        }
        self.cache_scope = "|".join(
            f"{product}={getattr(self._clients[product], 'endpoint', '')}"
            for product in self.products
        )

    @classmethod
    def from_config(
        cls, config: McpConfig, *, headers: dict[str, str] | None = None
    ) -> MCPClientRouter:
        """Build a router from static config, one client per server."""
        extra = dict(headers or {})
        clients: dict[str, MCPClient] = {}
        for server in config.servers:
            clients[server.product] = MCPClient(
                server.url,
                headers={**config.headers_for(server), **extra},
                timeout_seconds=config.timeout_seconds_for(server),
                sse_read_timeout_seconds=config.sse_read_timeout_seconds_for(server),
            )
            logger.info("MCP server: %s -> %s", server.product, server.url)
        read_only = {
            server.product: server.read_only_tools
            for server in config.servers
            if server.read_only_tools
        }
        blocked = {
            server.product: server.blocked_tools
            for server in config.servers
            if server.blocked_tools
        }
        return cls(clients, read_only_tools=read_only, blocked_tools=blocked)

    @property
    def products(self) -> list[str]:
        """Products this router can reach."""
        return sorted(self._clients)

    def client_for(self, product: str) -> MCPClient:
        """Return the client owning *product*."""
        client = self._clients.get(product)
        if client is None:
            raise MCPRoutingError(
                f"no MCP server configured for product {product!r}",
                details={"product": product, "known_products": self.products},
            )
        return client

    async def list_tools(self) -> McpCatalog:
        """Fetch and namespace the tool catalog across every routed product."""
        # tools.py imports the request-scoped router, which imports this module.
        # pylint: disable=import-outside-toplevel
        from deep_agents_sdk.integrations.mcp.tools import langchain_mcp_tool  # noqa: PLC0415

        langchain_tools: list[BaseTool] = []
        for product in self.products:
            patterns = self._read_only_tools.get(product, ())
            blocked = self._blocked_tools.get(product, ())
            langchain_tools.extend(
                langchain_mcp_tool(
                    tool,
                    product=product,
                    declared_read_only=any(fnmatchcase(tool.name, p) for p in patterns),
                )
                for tool in await self._cached_tools(product)
                if not any(fnmatchcase(tool.name, p) for p in blocked)
            )
        catalog = McpCatalog(tools=tuple(langchain_tools))
        logger.info("MCP catalog: %d tools across %s", len(catalog.tools), self.products)
        return catalog

    async def _cached_tools(self, product: str) -> list[Tool]:
        """The product's tool schemas: the same for every user, worth caching."""
        endpoint = getattr(self._clients[product], "endpoint", "")
        key = f"mcp:catalog:{product}:{endpoint}"
        cached = await cache().get(key)
        if cached is not None:
            return [Tool.model_validate(t) for t in json.loads(cached)]
        try:
            tools = await self._clients[product].list_tools()
        except MCPClientError as exc:
            logger.warning("MCP tools/list failed for %s: %s", product, exc.message)
            return []
        payload = json.dumps([t.model_dump(mode="json") for t in tools])
        await cache().set(key, payload, ttl_seconds=default_ttl_seconds())
        return tools

    async def invoke(self, product: str, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch one tool call by product and server-side name."""
        return await self.client_for(product).call_tool(name, arguments)

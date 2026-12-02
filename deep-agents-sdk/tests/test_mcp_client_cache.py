"""Catalog caching on MCPClientRouter."""

from __future__ import annotations

import pytest
from mcp.types import Tool, ToolAnnotations

from deep_agents_sdk.cache import cache
from deep_agents_sdk.config import McpConfig
from deep_agents_sdk.config.mcp import McpServerConfig
from deep_agents_sdk.integrations.mcp.client import MCPClientRouter
from deep_agents_sdk.integrations.mcp.errors import MCPClientError
from deep_agents_sdk.integrations.mcp.tools import langchain_tool_is_read_only


class _FakeClient:
    def __init__(self, tools: list[Tool] | None = None, error: Exception | None = None) -> None:
        self.calls = 0
        self._tools = tools or []
        self._error = error

    async def list_tools(self) -> list[Tool]:
        self.calls += 1
        if self._error:
            raise self._error
        return self._tools


def _tool(name: str) -> Tool:
    return Tool(name=name, description="d", input_schema={"type": "object"})


class _EndpointClient(_FakeClient):
    def __init__(self, tools: list[Tool], endpoint: str) -> None:
        super().__init__(tools)
        self.endpoint = endpoint


class TestCatalogCache:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_second_call_is_served_from_cache(self):
        client = _FakeClient([_tool("listItems")])
        router = MCPClientRouter({"inventory": client})

        await router.list_tools()
        await router.list_tools()

        assert client.calls == 1

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_cached_catalog_round_trips_the_tools(self):
        router = MCPClientRouter({"inventory": _FakeClient([_tool("listItems")])})

        first = await router.list_tools()
        second = await router.list_tools()

        names = ["inventory__listItems"]
        assert [t.name for t in first.tools] == [t.name for t in second.tools] == names

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_different_endpoints_dont_share_a_cache_entry(self):
        a = MCPClientRouter({"inventory": _EndpointClient([_tool("x")], "https://a/mcp")})
        b = MCPClientRouter({"inventory": _EndpointClient([_tool("x")], "https://b/mcp")})

        await a.list_tools()
        await b.list_tools()

        assert await cache().get("mcp:catalog:inventory:https://a/mcp") is not None
        assert await cache().get("mcp:catalog:inventory:https://b/mcp") is not None

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_failed_fetch_is_not_cached_and_is_retried(self):
        client = _FakeClient(error=MCPClientError("down"))
        router = MCPClientRouter({"inventory": client})

        assert not await router.list_tools()
        assert not await router.list_tools()
        assert client.calls == 2


class TestCacheScope:
    @pytest.mark.unit
    def test_it_names_the_endpoints_the_router_talks_to(self):
        config = McpConfig(
            servers=[McpServerConfig(product="inventory", url="https://mcp.example/inventory")]
        )

        assert MCPClientRouter.from_config(config).cache_scope == (
            "inventory=https://mcp.example/inventory"
        )


class TestDeclaredReadOnlyTools:
    """``read_only_tools`` for servers, like Notion's, that send no hints."""

    @staticmethod
    def _router(tools: list[Tool], patterns: tuple[str, ...]) -> MCPClientRouter:
        return MCPClientRouter({"notion": _FakeClient(tools)}, read_only_tools={"notion": patterns})

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_listed_tools_are_reads_and_the_rest_stay_writes(self):
        tools = [_tool("API-post-search"), _tool("API-get-users"), _tool("API-post-page")]
        router = self._router(tools, ("API-get-*", "API-post-search"))

        catalog = await router.list_tools()

        reads = {tool.name for tool in catalog.tools if langchain_tool_is_read_only(tool)}
        assert reads == {"notion__API-post-search", "notion__API-get-users"}

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_the_servers_own_hint_wins(self):
        writes = Tool(
            name="API-get-but-writes",
            input_schema={"type": "object"},
            annotations=ToolAnnotations(readOnlyHint=False),
        )
        router = self._router([writes], ("API-get-*",))

        (tool,) = (await router.list_tools()).tools

        assert not langchain_tool_is_read_only(tool, unknown_tools="read")

    @pytest.mark.unit
    def test_config_passes_the_patterns_to_the_router(self):
        config = McpConfig(
            servers=[
                McpServerConfig(
                    product="notion",
                    url="http://localhost:8201/mcp",
                    read_only_tools=("API-get-*",),
                )
            ]
        )

        router = MCPClientRouter.from_config(config)

        assert router._read_only_tools == {"notion": ("API-get-*",)}


class TestBlockedTools:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_blocked_tool_never_reaches_the_catalog(self):
        tools = [_tool("API-post-page"), _tool("API-delete-a-block")]
        router = MCPClientRouter(
            {"notion": _FakeClient(tools)}, blocked_tools={"notion": ("API-delete-*",)}
        )

        catalog = await router.list_tools()

        assert [tool.name for tool in catalog.tools] == ["notion__API-post-page"]

    @pytest.mark.unit
    def test_config_passes_blocked_tools_to_the_router(self):
        config = McpConfig(
            servers=[
                McpServerConfig(
                    product="notion",
                    url="http://localhost:8201/mcp",
                    blocked_tools=("API-delete-*",),
                )
            ]
        )

        assert MCPClientRouter.from_config(config)._blocked_tools == {"notion": ("API-delete-*",)}

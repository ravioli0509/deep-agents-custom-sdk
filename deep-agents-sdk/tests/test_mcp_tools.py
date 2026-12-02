"""MCP tools wrapped as LangChain tools."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import StructuredTool
from tool_fixtures import mcp_tool

from deep_agents_sdk.integrations.mcp.client import MCPClientRouter
from deep_agents_sdk.integrations.mcp.context import mcp_router_scope
from deep_agents_sdk.integrations.mcp.errors import MCPToolError
from deep_agents_sdk.integrations.mcp.tools import (
    langchain_tool_display_name,
    langchain_tool_is_read_only,
    tool_catalog_text,
)

_STOCK_SCHEMA = {
    "type": "object",
    "properties": {"warehouse_id": {"type": "string"}},
    "required": ["warehouse_id"],
}
_CREATE_SCHEMA = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "supplier_id": {"type": "string"},
        "category_id": {"type": "string"},
    },
}


def _stock():
    return mcp_tool("getStockReport", "read", description="Stock levels", schema=_STOCK_SCHEMA)


def _create():
    return mcp_tool("createItem", "create", description="Create an item", schema=_CREATE_SCHEMA)


class TestWrapping:
    @pytest.mark.unit
    def test_a_tool_is_namespaced_by_product(self):
        tool = _stock()

        assert isinstance(tool, StructuredTool)
        assert tool.name == "inventory__getStockReport"
        assert tool.args == _STOCK_SCHEMA["properties"]
        assert tool.metadata["mcp"]["product"] == "inventory"

    @pytest.mark.unit
    def test_read_only_hint_decides_reads_and_writes(self):
        assert langchain_tool_is_read_only(_stock()) is True
        assert langchain_tool_is_read_only(_create()) is False

    @pytest.mark.unit
    def test_a_missing_hint_is_a_write_by_default(self):
        mystery = mcp_tool("mystery", None)

        assert langchain_tool_is_read_only(mystery) is False
        assert langchain_tool_is_read_only(mystery, unknown_tools="read") is True

    @pytest.mark.unit
    def test_the_mcp_title_is_the_display_name(self):
        tool = mcp_tool("search", product="github", title="Search issues")

        assert langchain_tool_display_name(tool) == "Search issues"


class TestDispatch:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_tool_dispatches_by_product_and_server_name(self):
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(return_value="120 in stock")

        with mcp_router_scope(router):
            result = await _stock().ainvoke({"warehouse_id": "w1"})

        assert result == "120 in stock"
        router.invoke.assert_awaited_once_with(
            "inventory", "getStockReport", {"warehouse_id": "w1"}
        )

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_failure_comes_back_as_text_so_the_model_can_recover(self):
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(side_effect=MCPToolError("warehouse not found"))

        with mcp_router_scope(router):
            result = await _stock().ainvoke({"warehouse_id": "missing"})

        assert "warehouse not found" in result


class TestSubagentCatalog:
    @pytest.mark.unit
    def test_optional_fields_of_a_write_are_named(self):
        # The mutator cannot fill an optional field the catalog never names.
        catalog = tool_catalog_text([_create()])

        assert "supplier_id" in catalog
        assert "category_id" in catalog

    @pytest.mark.unit
    def test_an_empty_catalog_says_so(self):
        assert tool_catalog_text([]) == "(no tools available)"

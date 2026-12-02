"""Product scoping and write classification."""

from __future__ import annotations

import pytest
from tool_fixtures import mcp_tool

from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.mcp.tools import tool_operation_kind
from deep_agents_sdk.models import OperationKind
from deep_agents_sdk.service.tool_filter import filter_catalog, mutating_tool_names


def _names(catalog: McpCatalog) -> list[str]:
    return [tool.name for tool in catalog.tools]


@pytest.mark.unit
def test_tools_of_configured_products_are_kept():
    catalog = McpCatalog(tools=(mcp_tool("getStock"), mcp_tool("search", product="github")))

    assert _names(filter_catalog(catalog, ["inventory"])) == ["inventory__getStock"]


@pytest.mark.unit
def test_a_destructive_hint_never_removes_a_tool():
    # Notion marks every write destructiveHint; dropping those would drop them all.
    catalog = McpCatalog(tools=(mcp_tool("deleteItem", "delete"),))

    assert _names(filter_catalog(catalog, ["inventory"])) == ["inventory__deleteItem"]


@pytest.mark.unit
def test_writes_are_everything_but_reads():
    tools = [mcp_tool("getStock"), mcp_tool("createItem", "create")]

    assert mutating_tool_names(tools) == frozenset({"inventory__createItem"})


@pytest.mark.unit
def test_a_tool_with_no_hint_is_a_write_unless_unknown_tools_is_read():
    mystery = [mcp_tool("mystery", None)]

    assert mutating_tool_names(mystery) == frozenset({"inventory__mystery"})
    assert mutating_tool_names(mystery, unknown_tools="read") == frozenset()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("read", OperationKind.READ),
        ("create", OperationKind.CREATE),
        ("update", OperationKind.UPDATE),
        ("delete", OperationKind.DELETE),
        (None, OperationKind.CREATE),
    ],
)
def test_annotations_decide_the_operation_kind(kind, expected):
    assert tool_operation_kind(mcp_tool("tool", kind)) is expected

"""An agent's tool surface is scoped to its configured products."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

from deep_agents_sdk.config import AgentConfig, AppConfig, McpConfig, ModelConfig
from deep_agents_sdk.config.mcp import McpServerConfig
from deep_agents_sdk.integrations.mcp.catalog import McpCatalog
from deep_agents_sdk.integrations.mcp.client import MCPClientRouter
from deep_agents_sdk.integrations.mcp.context import mcp_router_scope
from deep_agents_sdk.service.agent import CustomDeepAgent


def _config(products: tuple[str, ...] = ("inventory",)) -> AppConfig:
    return AppConfig(
        name="inventory-agent",
        env="local",
        model=ModelConfig(api_key=SecretStr("sk-ant-test"), anthropic_model_id="claude-sonnet-5"),
        mcp=McpConfig(
            servers=[McpServerConfig(product="inventory", url="https://mcp.example/inventory")],
            auth_token=SecretStr("secret-token"),
        ),
        agent=AgentConfig(products=products),
    )


def _router(products: list[str]) -> MCPClientRouter:
    router = MagicMock(spec=MCPClientRouter)
    router.products = products
    router.list_tools = AsyncMock(return_value=McpCatalog())
    return router


class TestProductScope:
    @pytest.mark.unit
    def test_listed_products_hide_other_servers(self):
        # Every other product's tools belong to that product's own agent;
        # carrying them cost 178KB of schema on every model call.
        agent = CustomDeepAgent(_config())

        with mcp_router_scope(_router(["inventory", "expense", "box"])):
            assert agent._products() == ["inventory"]

    @pytest.mark.unit
    def test_a_product_with_no_server_is_ignored(self):
        agent = CustomDeepAgent(_config(products=("inventory", "crm")))

        with mcp_router_scope(_router(["inventory"])):
            assert agent._products() == ["inventory"]

    @pytest.mark.unit
    def test_no_overlap_yields_no_products(self):
        agent = CustomDeepAgent(_config())

        with mcp_router_scope(_router(["expense"])):
            assert agent._products() == []

    @pytest.mark.unit
    def test_empty_products_means_every_configured_server(self):
        agent = CustomDeepAgent(_config(products=()))

        with mcp_router_scope(_router(["inventory", "expense"])):
            assert agent._products() == ["inventory", "expense"]

        assert AgentConfig().products == ()

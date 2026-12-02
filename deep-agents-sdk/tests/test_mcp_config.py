"""MCP server config and credential handling."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from deep_agents_sdk.config.mcp import McpConfig, McpServerConfig
from deep_agents_sdk.integrations.mcp.client import MCPClientRouter

_NOTION = McpServerConfig(product="notion", url="http://localhost:8201/mcp")
_GITHUB_URL = "https://api.githubcopilot.com/mcp/"


@pytest.mark.unit
def test_a_server_is_reached_at_its_own_url():
    config = McpConfig(servers=[_NOTION])

    assert config.endpoint("notion") == "http://localhost:8201/mcp"
    assert config.endpoint("github") is None


@pytest.mark.unit
def test_a_server_needs_a_url():
    with pytest.raises(ValidationError):
        McpServerConfig(product="notion")  # type: ignore[call-arg]


@pytest.mark.unit
def test_gateway_fields_are_gone():
    with pytest.raises(ValidationError):
        McpConfig(base_url="http://localhost:5502", servers=[_NOTION])  # type: ignore[call-arg]


@pytest.mark.unit
def test_duplicate_product_keys_are_rejected():
    with pytest.raises(ValidationError, match="duplicate MCP product"):
        McpConfig(servers=[_NOTION, McpServerConfig(product="notion", url="http://other/mcp")])


@pytest.mark.unit
def test_no_auth_header_when_no_token_is_configured():
    assert McpConfig(servers=[_NOTION]).headers() == {}


@pytest.mark.unit
def test_a_server_can_override_the_shared_credential():
    github = McpServerConfig(
        product="github", url=_GITHUB_URL, auth_token=SecretStr("Bearer ghp_xxx")
    )
    config = McpConfig(auth_token=SecretStr("shared"), servers=[_NOTION, github])

    assert config.headers_for(_NOTION) == {"Authorization": "shared"}
    assert config.headers_for(github) == {"Authorization": "Bearer ghp_xxx"}


@pytest.mark.unit
def test_the_router_gives_each_server_its_own_client():
    github = McpServerConfig(
        product="github",
        url=_GITHUB_URL,
        auth_token=SecretStr("Bearer ghp_xxx"),
        timeout_seconds=5,
    )
    config = McpConfig(auth_token=SecretStr("shared"), servers=[_NOTION, github])

    router = MCPClientRouter.from_config(config)

    assert router.products == ["github", "notion"]
    notion, gh = router.client_for("notion"), router.client_for("github")
    assert notion.endpoint == "http://localhost:8201/mcp"
    assert gh.endpoint == _GITHUB_URL
    assert notion.headers == {"Authorization": "shared"}
    assert gh.headers == {"Authorization": "Bearer ghp_xxx"}
    assert notion.timeout.connect == 30
    assert gh.timeout.connect == 5


@pytest.mark.unit
def test_extra_headers_overlay_the_configured_token():
    config = McpConfig(servers=[_NOTION], auth_token=SecretStr("static-token"))

    router = MCPClientRouter.from_config(config, headers={"Authorization": "Bearer other"})

    assert router.client_for("notion").headers["Authorization"] == "Bearer other"

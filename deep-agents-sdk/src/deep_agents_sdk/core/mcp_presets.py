"""Public MCP servers the scaffold knows by name: ``new --mcp notion``.

A preset is the URL a server is normally run at, the environment variable that
holds its token, and what the agent needs to know about its tools. Notion's
official server sends no ``readOnlyHint``, so without ``read_only_tools`` every
tool counts as a write and the investigator cannot even search.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class McpPreset:
    """How to reach one well-known MCP server, and how to treat its tools."""

    url: str
    auth_env: str | None = None
    read_only_tools: tuple[str, ...] = ()
    blocked_tools: tuple[str, ...] = ()


MCP_PRESETS: dict[str, McpPreset] = {
    "wikipedia": McpPreset(url="http://localhost:8200/mcp"),
    "notion": McpPreset(
        url="http://localhost:8201/mcp",
        auth_env="NOTION_MCP_BEARER",
        read_only_tools=(
            "API-get-*",
            "API-retrieve-*",
            "API-post-search",
            "API-query-data-source",
            "API-list-data-source-templates",
        ),
        blocked_tools=("API-delete-a-block",),
    ),
    "github": McpPreset(url="https://api.githubcopilot.com/mcp/", auth_env="GITHUB_MCP_TOKEN"),
}

"""Built-in web tools: a safe, read-only page fetcher."""

from deep_agents_sdk.integrations.web.fetch import WebFetcher, WebFetchError
from deep_agents_sdk.integrations.web.tools import WEB_FETCH_TOOL, web_fetch_tool, web_tools

__all__ = ["WEB_FETCH_TOOL", "WebFetchError", "WebFetcher", "web_fetch_tool", "web_tools"]

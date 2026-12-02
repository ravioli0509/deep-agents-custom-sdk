"""Per-request access to the routed MCP client."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deep_agents_sdk.integrations.mcp.client import MCPClientRouter

_router: ContextVar[MCPClientRouter | None] = ContextVar("mcp_router", default=None)


def mcp_router() -> MCPClientRouter:
    """Return the router bound to the current request."""
    router = _router.get()
    if router is None:
        msg = "no MCP router bound to this context — call inside mcp_router_scope()"
        raise RuntimeError(msg)
    return router


@contextmanager
def mcp_router_scope(router: MCPClientRouter) -> Iterator[None]:
    """Bind *router* for the duration of the block."""
    token = _router.set(router)
    try:
        yield
    finally:
        _router.reset(token)

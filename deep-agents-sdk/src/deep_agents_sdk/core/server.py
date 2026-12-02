"""Composition root for the A2A HTTP server."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.utils import DEFAULT_RPC_URL
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from deep_agents_sdk.cache import configure_cache
from deep_agents_sdk.config import AppConfig, load_config
from deep_agents_sdk.core.a2a_executor import CustomDeepAgentExecutor
from deep_agents_sdk.core.agent_card import build_agent_card
from deep_agents_sdk.core.env import load_env
from deep_agents_sdk.core.plugin_lookup import entry_plugin
from deep_agents_sdk.plugin import DomainPlugin
from deep_agents_sdk.utils.agent_home import agent_home
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


async def _health(_request: Request) -> JSONResponse:
    """Liveness probe."""
    return JSONResponse({"status": "ok"})


def build_app(config: AppConfig | None = None, plugin: DomainPlugin | None = None) -> Starlette:
    """Wire every layer and return the ASGI app."""
    load_env()
    resolved = config or load_config()
    configure_cache(resolved.cache.url, resolved.cache.ttl_seconds)
    card = build_agent_card(resolved)
    plugin = plugin or entry_plugin()
    handler = DefaultRequestHandler(
        agent_executor=CustomDeepAgentExecutor(resolved, plugin=plugin),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    rpc_path = resolved.server.rpc_path
    compat = resolved.server.v0_3_compat
    routes: list[Route] = [
        *create_agent_card_routes(card),
        *create_jsonrpc_routes(handler, rpc_path, enable_v0_3_compat=compat),
        Route("/health", _health, methods=["GET"]),
    ]
    if rpc_path != DEFAULT_RPC_URL:
        # The SDK client posts to "/"; some A2A clients post to "/a2a/".
        routes.extend(create_jsonrpc_routes(handler, DEFAULT_RPC_URL, enable_v0_3_compat=compat))
    logger.info(
        "A2A app built: name=%s plugin=%s rpc=%s v0_3_compat=%s products=%s",
        resolved.name,
        plugin.name,
        rpc_path,
        compat,
        [s.product for s in resolved.mcp.servers],
    )
    return Starlette(routes=routes)


def serve(*, reload: bool = False, plugin: DomainPlugin | None = None) -> None:
    """Run the A2A server with uvicorn."""
    load_env()
    config = load_config()
    logger.info(
        "Serving %s on %s:%d (reload=%s)",
        config.name,
        config.server.host,
        config.server.port,
        reload,
    )
    if reload:
        uvicorn.run(
            "deep_agents_sdk.core.server:build_app",
            factory=True,
            reload=True,
            # This agent's config, prompts, skills, and plugin.
            reload_dirs=[str(Path(__file__).resolve().parents[1]), str(agent_home())],
            host=config.server.host,
            port=config.server.port,
        )
        return
    uvicorn.run(build_app(config, plugin), host=config.server.host, port=config.server.port)

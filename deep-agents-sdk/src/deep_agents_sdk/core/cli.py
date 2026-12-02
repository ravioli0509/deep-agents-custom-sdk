"""Command-line entry points: serve over A2A, call or chat over A2A, or run in-process."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from deep_agents_sdk.cache import configure_cache
from deep_agents_sdk.config import load_config
from deep_agents_sdk.core.client import call_agent
from deep_agents_sdk.core.env import load_env
from deep_agents_sdk.core.server import serve
from deep_agents_sdk.integrations.mcp import MCPClientRouter, mcp_router_scope
from deep_agents_sdk.models import (
    CHOICE_INTERRUPT_KIND,
    StreamChart,
    StreamChunk,
    StreamComplete,
    StreamError,
    StreamThought,
)
from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin
from deep_agents_sdk.repl import add_chat_arguments, add_gui_arguments, chat_main, gui_main
from deep_agents_sdk.service import CustomDeepAgent
from deep_agents_sdk.utils.agent_home import agent_home


async def run_turn(
    prompt: str,
    *,
    env: str | None,
    plugin: DomainPlugin = DEFAULT_PLUGIN,
) -> int:
    """Run one turn in-process, bypassing the A2A boundary."""
    load_env()
    config = load_config(env)
    configure_cache(config.cache.url, config.cache.ttl_seconds)

    agent = CustomDeepAgent(config, plugin=plugin)
    exit_code = 0

    with mcp_router_scope(MCPClientRouter.from_config(config.mcp)):
        async for event in agent.run(prompt, thread_id=str(uuid.uuid4())):
            match event:
                case StreamThought(tool_name=name, display_name=label, status=status):
                    print(f"\n  [{status}] {label or name}", file=sys.stderr)
                case StreamChart(chart=chart):
                    print(f"\n  [chart:{chart.kind}] {chart.title}", file=sys.stderr)
                case StreamChunk(text=text):
                    print(text, end="", flush=True)
                case StreamComplete(usage=usage, tool_calls=tool_calls):
                    print(
                        f"\n\n--- {tool_calls} tool calls, {usage.model_calls} model calls, "
                        f"{usage.input_tokens} in / {usage.output_tokens} out "
                        f"({usage.cache_read_input_tokens} cache read) ---",
                        file=sys.stderr,
                    )
                case StreamError(message=message, error_codes=codes):
                    print(f"\nERROR {list(codes)}: {message}", file=sys.stderr)
                    exit_code = 1

    for attempt in agent.last_mutation_attempts:
        print(f"MUTATION TRIPWIRE: {attempt.tool_name} {attempt.arguments}", file=sys.stderr)
    for item in agent.last_interrupts:
        value = getattr(item, "value", None)
        if not isinstance(value, dict) or value.get("kind") != CHOICE_INTERRUPT_KIND:
            continue
        print(f"\nCHOICE: {value.get('question')}", file=sys.stderr)
        for option in value.get("options") or []:
            if isinstance(option, dict):
                print(f"  [{option.get('id')}] {option.get('label')}", file=sys.stderr)

    return exit_code


def main(argv: list[str] | None = None, *, plugin: DomainPlugin = DEFAULT_PLUGIN) -> int:
    """Parse arguments and dispatch to a subcommand."""
    parser = argparse.ArgumentParser(description="Deep agent")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_parser = sub.add_parser("serve", help="Serve the agent over A2A.")
    serve_parser.add_argument("--env", default=None, help="Config environment.")
    serve_parser.add_argument("--reload", action="store_true", help="Restart on source changes.")

    call_parser = sub.add_parser("call", help="Call a running agent over A2A.")
    call_parser.add_argument("prompt", help="The user message.")
    call_parser.add_argument("--url", default="http://localhost:8080", help="Agent base URL.")

    chat_parser = sub.add_parser("chat", help="Chat with this or any running agent over A2A.")
    add_chat_arguments(chat_parser)

    gui_parser = sub.add_parser("gui", help="Chat with a running agent in the browser.")
    add_gui_arguments(gui_parser)

    run_parser = sub.add_parser("run", help="Run one turn in-process, without A2A.")
    run_parser.add_argument("prompt", help="The user message.")
    run_parser.add_argument("--env", default=None, help="Config environment.")

    args = parser.parse_args(argv)
    load_env()

    if args.command == "serve":
        serve(reload=args.reload, plugin=plugin)
        return 0
    if args.command == "chat":
        return chat_main(args, home=agent_home())
    if args.command == "gui":
        return gui_main(args)
    if args.command == "call":
        return asyncio.run(call_agent(args.prompt, base_url=args.url))
    return asyncio.run(run_turn(args.prompt, env=args.env, plugin=plugin))

"""Interactive chat with any A2A agent: ``python -m deep_agents_sdk chat``."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from deep_agents_sdk.repl.agents import URLS_ENV, discover_agents, parse_target

__all__ = ["add_chat_arguments", "add_gui_arguments", "chat_main", "gui_main"]


def add_chat_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags shared by every ``chat`` entry point."""
    parser.add_argument(
        "--url",
        default=None,
        help="Agent to open first (base URL). Defaults to the first discovered agent.",
    )
    parser.add_argument(
        "--agent",
        action="append",
        default=[],
        metavar="[NAME=]URL",
        help=f"Add an agent to the list. Repeatable. Also read from ${URLS_ENV}.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="ID",
        help="Resume a saved session (the latest when no id is given).",
    )


def _quiet_logs() -> None:
    """Keep request logs out of the conversation. Warnings and errors still show."""
    logging.getLogger().setLevel(logging.WARNING)


def chat_main(args: argparse.Namespace, *, home: Path | None = None) -> int:
    """Run the REPL from parsed ``chat`` arguments."""
    # Imported here so serve/run never pay for prompt_toolkit and Rich.
    # pylint: disable-next=import-outside-toplevel
    from deep_agents_sdk.repl.chat import run_chat  # noqa: PLC0415

    _quiet_logs()

    try:
        agents = discover_agents(args.agent, home=home)
        initial = parse_target(args.url, source="--url") if args.url else None
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    if initial is not None:
        agents = [initial, *[a for a in agents if a.url != initial.url]]
    return asyncio.run(run_chat(agents, initial=initial, resume=args.resume))


def add_gui_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags for the browser chat."""
    parser.add_argument("--url", default="http://localhost:8110", help="Agent base URL.")
    parser.add_argument("--host", default="127.0.0.1", help="Address to serve the page on.")
    parser.add_argument("--port", type=int, default=8300, help="Port to serve the page on.")
    parser.add_argument("--open", action="store_true", help="Open the page in a browser.")


def gui_main(args: argparse.Namespace) -> int:
    """Serve the browser chat from parsed ``gui`` arguments."""
    # Imported here so serve/run never pay for the web UI.
    # pylint: disable-next=import-outside-toplevel
    from deep_agents_sdk.repl.gui import run_gui  # noqa: PLC0415

    _quiet_logs()

    return run_gui(url=args.url, host=args.host, port=args.port, open_browser=args.open)

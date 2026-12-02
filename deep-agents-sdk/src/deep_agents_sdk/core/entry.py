"""Run an agent from its own entry module."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from deep_agents_sdk.core import cli
from deep_agents_sdk.core.plugin_lookup import ENTRY_ENV, entry_plugin
from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin

__all__ = ["ENTRY_ENV", "entry_plugin", "run"]


def run(*, home: Path, plugin: DomainPlugin | None = None, argv: list[str] | None = None) -> int:
    """Serve, call, or run the agent at *home*."""
    os.environ.setdefault("AGENT_HOME", str(home))
    # A reload worker imports the app by name, so the plugin has to be re-imported.
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    if spec is not None and spec.name:
        os.environ[ENTRY_ENV] = spec.name
    return cli.main(argv, plugin=plugin or DEFAULT_PLUGIN)

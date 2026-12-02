"""Find the plugin the running agent's entry module declared."""

from __future__ import annotations

import importlib
import os

from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin

ENTRY_ENV = "AGENT_ENTRY"
"""The running agent's entry module, for processes that must find its plugin again."""


def entry_plugin() -> DomainPlugin:
    """Return the plugin the running agent's entry module declares."""
    name = os.environ.get(ENTRY_ENV)
    if not name:
        return DEFAULT_PLUGIN
    plugin = getattr(importlib.import_module(name), "PLUGIN", None)
    if plugin is None:
        return DEFAULT_PLUGIN
    if not isinstance(plugin, DomainPlugin):
        msg = f"{name}.PLUGIN is a {type(plugin).__name__}, not a DomainPlugin"
        raise TypeError(msg)
    return plugin

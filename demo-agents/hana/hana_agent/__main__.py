"""Serve, call, or run the agent: ``python -m hana_agent serve|call|run``."""

from __future__ import annotations

import os
from pathlib import Path

from deep_agents_sdk import run
from hana_agent.plugin import plugin

HOME = Path(__file__).resolve().parents[1]
"""This agent's directory: ``config/`` and ``skills/``."""
PLUGIN = plugin
"""This agent's domain code; ``None`` runs on the harness defaults."""

# Config files are named ``<AGENT_CONFIG_NAME>.<env>.yaml``. Set at import, not
# under the guard below: a ``serve --reload`` worker imports this module by name.
os.environ.setdefault("AGENT_CONFIG_NAME", "hana-agent")

if __name__ == "__main__":
    raise SystemExit(run(home=HOME, plugin=PLUGIN))

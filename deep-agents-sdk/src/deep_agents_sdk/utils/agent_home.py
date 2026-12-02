"""Which product agent this process is.

``AGENT_HOME`` is the directory with ``config/`` and ``skills/``.
``AGENT_CONFIG_NAME`` is the config-file stem. Both are read after ``.env``.
"""

from __future__ import annotations

import os
from pathlib import Path


def agent_home() -> Path:
    """Return this agent's home directory."""
    return Path(os.environ.get("AGENT_HOME") or ".").resolve()


def agent_config_name() -> str:
    """Return the stem of this agent's config files."""
    return os.environ.get("AGENT_CONFIG_NAME") or f"{agent_home().name}-agent"

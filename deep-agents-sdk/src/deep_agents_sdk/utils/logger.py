"""Module-level logger factory."""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

_STATE = SimpleNamespace(configured=False)


def _configure_root() -> None:
    """Attach a single stderr handler to the root logger, once per process."""
    if _STATE.configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s | %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    _STATE.configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, configuring root output on first use."""
    _configure_root()
    return logging.getLogger(name)

"""YAML config loading.

The only module permitted to read ``os.environ`` outside of settings objects.
"""

from __future__ import annotations

import os
from typing import Any

import yaml

from deep_agents_sdk.config.app import AppConfig
from deep_agents_sdk.utils.agent_home import agent_config_name, agent_home

_ENVAR_PREFIX = "ENVAR="


def replace_envars(node: Any) -> Any:
    """Resolve ``ENVAR=NAME`` placeholders against the process environment."""
    if isinstance(node, dict):
        return {key: replace_envars(value) for key, value in node.items()}
    if isinstance(node, list):
        return [replace_envars(item) for item in node]
    if isinstance(node, str) and node.startswith(_ENVAR_PREFIX):
        spec = node.removeprefix(_ENVAR_PREFIX)
        var, _, fallback = spec.partition(":")
        value = os.environ.get(var)
        if value:
            return value
        if fallback:
            return fallback
        msg = f"config references unset environment variable {var!r}"
        raise ValueError(msg)
    return node


def load_config(env: str | None = None) -> AppConfig:
    """Load and validate the config for *env*."""
    resolved = env or os.environ.get("APP_ENV", "local")
    path = agent_home() / "config" / "app" / f"{agent_config_name()}.{resolved}.yaml"
    if not path.is_file():
        msg = f"no config file at {path}"
        raise FileNotFoundError(msg)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(replace_envars(raw))

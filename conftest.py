"""Test isolation for the process-wide cache singleton."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

# Tests never send traces. mise loads the repo .env into every `uv run`, so a
# developer's LANGSMITH_TRACING=true and API key would otherwise reach the test
# process and upload fake tool calls to their project. Set before langsmith is
# imported: it caches these variables on first read.
for _key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[_key] = "false"
for _key in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
    os.environ.pop(_key, None)

from deep_agents_sdk.cache import reset_cache  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_cache() -> Iterator[None]:
    """Give every test its own cache; a shared one lets tests leak into each other."""
    reset_cache()
    yield
    reset_cache()

"""Keep LangSmith trace uploads small enough to finish."""

from __future__ import annotations

import os
from typing import Any

import langsmith
import langsmith.client as langsmith_client

from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_UPLOAD_TIMEOUT_SECONDS = 120

# Each middleware span copies tool results. Cap the strings.
_TRACE_STRING_CHARS = 32_000

_TRACING_ENV_KEYS = (
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)


def cap_trace_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Clip long strings in a traced inputs, outputs, or metadata dict."""
    capped = _cap_trace_value(payload)
    if isinstance(capped, dict):
        return capped
    return {"value": capped}


def configure_langsmith_upload() -> None:
    """Apply the ingest timeout and payload cap when tracing is enabled."""
    enabled = any(
        os.environ.get(key, "").strip().lower() in {"1", "true"} for key in _TRACING_ENV_KEYS
    )
    if not enabled:
        return

    langsmith_client._TRACING_SEND_TIMEOUT = (  # pylint: disable=protected-access
        _UPLOAD_TIMEOUT_SECONDS,
        _UPLOAD_TIMEOUT_SECONDS,
    )
    langsmith.configure(
        client=langsmith.Client(
            hide_inputs=cap_trace_payload,
            hide_outputs=cap_trace_payload,
            hide_metadata=cap_trace_payload,
        )
    )
    logger.info(
        "LangSmith ingest timeout set to %ds, traced strings capped at %d chars",
        _UPLOAD_TIMEOUT_SECONDS,
        _TRACE_STRING_CHARS,
    )


def _cap_trace_value(value: Any) -> Any:
    """Clip one traced value, walking dicts and lists."""
    if isinstance(value, str):
        if len(value) <= _TRACE_STRING_CHARS:
            return value
        omitted = len(value) - _TRACE_STRING_CHARS
        return f"{value[:_TRACE_STRING_CHARS]}...[{omitted} chars omitted]"
    if isinstance(value, dict):
        return {str(key): _cap_trace_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cap_trace_value(item) for item in value]
    return value

"""LangSmith ingest timeout and payload cap when tracing is enabled."""

from __future__ import annotations

import langsmith
import langsmith.client as langsmith_client
import pytest

from deep_agents_sdk.monitoring.langsmith_upload import (
    cap_trace_payload,
    configure_langsmith_upload,
)

_TRACING_KEYS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")


@pytest.mark.unit
def test_upload_timeout_covers_a_large_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(langsmith_client, "_TRACING_SEND_TIMEOUT", (3, 10))
    for key in _TRACING_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    configured: dict[str, object] = {}

    def fake_client(**kwargs: object) -> dict[str, object]:
        return kwargs

    def fake_configure(**kwargs: object) -> None:
        configured.update(kwargs)

    monkeypatch.setattr(langsmith, "Client", fake_client)
    monkeypatch.setattr(langsmith, "configure", fake_configure)

    configure_langsmith_upload()

    assert langsmith_client._TRACING_SEND_TIMEOUT == (120, 120)
    client = configured["client"]
    assert isinstance(client, dict)
    assert client["hide_inputs"] is cap_trace_payload
    assert client["hide_outputs"] is cap_trace_payload


@pytest.mark.unit
def test_cap_trace_payload_clips_a_long_string() -> None:
    text = "x" * 40_000
    capped = cap_trace_payload({"messages": [{"content": text}, {"content": "ok"}]})
    content = capped["messages"][0]["content"]
    assert content.startswith("x" * 100)
    assert content.endswith("[8000 chars omitted]")
    assert capped["messages"][1]["content"] == "ok"


@pytest.mark.unit
def test_upload_timeout_is_unchanged_when_tracing_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(langsmith_client, "_TRACING_SEND_TIMEOUT", (3, 10))
    for key in _TRACING_KEYS:
        monkeypatch.delenv(key, raising=False)

    configure_langsmith_upload()

    assert langsmith_client._TRACING_SEND_TIMEOUT == (3, 10)

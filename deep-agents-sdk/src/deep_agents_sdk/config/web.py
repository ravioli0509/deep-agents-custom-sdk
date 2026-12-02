"""Settings for the agent's web fetch tool."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_USER_AGENT = "deep-agents-sdk/0.1 (+https://github.com/ravioli0509/deep-agents-custom-sdk)"


class WebSettings(BaseModel):
    """Limits for reading web pages the agent is pointed at."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fetch: bool = Field(
        default=False,
        description="Give the investigator a ``web__fetch`` tool that reads one web page.",
    )
    allowed_hosts: tuple[str, ...] = Field(
        default=(),
        description=(
            "Host patterns the tool may reach, such as ``en.wikipedia.org`` or "
            "``*.wikipedia.org``. Empty allows any public host. Private, loopback and "
            "link-local addresses are never reachable, whatever this says."
        ),
    )
    max_chars: int = Field(
        default=30_000, ge=1_000, description="Text returned per page; the rest is cut."
    )
    max_bytes: int = Field(
        default=2 * 1024 * 1024, ge=1_024, description="Largest response body read."
    )
    max_redirects: int = Field(default=5, ge=0, le=10, description="Redirects followed per fetch.")
    timeout_seconds: float = Field(default=20.0, gt=0, description="Per-request timeout.")
    user_agent: str = Field(
        default=DEFAULT_USER_AGENT,
        min_length=1,
        description=(
            "Sent with every request. Name your project and a way to reach you: sites "
            "throttle anonymous or shared agents (Wikipedia answers them with HTTP 429)."
        ),
    )

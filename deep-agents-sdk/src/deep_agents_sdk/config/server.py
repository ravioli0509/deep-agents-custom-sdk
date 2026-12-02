"""A2A server and agent-card settings."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ServerConfig(BaseModel):
    """HTTP bind settings and the identity published on the agent card."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = Field(default="0.0.0.0", description="Bind address.")
    port: int = Field(default=8080, gt=0, le=65535, description="Bind port.")
    public_url: str = Field(
        default="http://localhost:8080",
        min_length=1,
        description="URL clients reach this agent on; published in the agent card.",
    )
    rpc_path: str = Field(
        default="/a2a/",
        min_length=1,
        description=(
            "Path the JSON-RPC endpoint is served on and advertised at. "
            "``/a2a/`` is the usual A2A path; the a2a-sdk default ``/`` is "
            "mounted alongside it."
        ),
    )
    v0_3_compat: bool = Field(
        default=True,
        description=("Accept A2A v0.3 requests (``SendStreamingMessage``) as well as v1.0."),
    )
    agent_version: str = Field(default="0.1.0", description="Version on the agent card.")
    agent_description: str = Field(
        default="Answers questions about the connected product for this caller.",
        description="Description on the agent card.",
    )

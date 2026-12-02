"""MCP server routing settings."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class McpServerConfig(BaseModel):
    """One MCP server this agent talks to: a public or third-party endpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    product: str = Field(
        ...,
        min_length=1,
        description="Namespace for this server's tools, e.g. ``notion`` or ``github``.",
    )
    url: str = Field(
        ...,
        min_length=1,
        description="The server's streamable-HTTP MCP endpoint.",
    )
    auth_header: str | None = Field(
        default=None,
        description="Overrides ``mcp.auth_header`` for this server only.",
    )
    auth_token: SecretStr | None = Field(
        default=None,
        description="Overrides ``mcp.auth_token`` for this server only.",
    )
    timeout_seconds: int | None = Field(
        default=None,
        gt=0,
        description="Overrides ``mcp.timeout_seconds`` for this server only.",
    )
    sse_read_timeout_seconds: int | None = Field(
        default=None,
        gt=0,
        description="Overrides ``mcp.sse_read_timeout_seconds`` for this server only.",
    )
    blocked_tools: tuple[str, ...] = Field(
        default=(),
        description=(
            "Glob patterns on the server's own tool names, such as "
            "``API-delete-*``. A match never reaches the agent: not as a read, not "
            "as a write, not in the mutator's catalog."
        ),
    )
    read_only_tools: tuple[str, ...] = Field(
        default=(),
        description=(
            "Third-party tools that only read, for a server that does not annotate "
            "them. Glob patterns on the server's own tool names, such as "
            "``API-get-*``. A match with no ``readOnlyHint`` of its own is treated as "
            "``readOnlyHint: true``. An explicit hint from the server always wins, and "
            "every other tool still follows ``agent.safety.unknown_tools``."
        ),
    )


class McpConfig(BaseModel):
    """MCP transport and routing settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    servers: list[McpServerConfig] = Field(
        default_factory=list,
        description="MCP servers this agent may route to. Each has its own product key.",
    )
    timeout_seconds: int = Field(default=30, gt=0, description="Connect/write timeout.")
    sse_read_timeout_seconds: int = Field(
        default=120, gt=0, description="Read timeout; SSE streams can be long."
    )
    auth_header: str = Field(
        default="Authorization",
        min_length=1,
        description=(
            "Default header that carries a token. A server may override it. "
            "Include a ``Bearer `` prefix in the token when this is Authorization."
        ),
    )
    auth_token: SecretStr | None = Field(
        default=None,
        description=(
            "Default credential, usually via an ``ENVAR=`` placeholder. A server "
            "may override it. Leave unset when the server needs none."
        ),
    )

    @model_validator(mode="after")
    def _each_product_is_named_once(self) -> McpConfig:
        """Reject duplicate product keys."""
        seen: set[str] = set()
        for server in self.servers:
            if server.product in seen:
                msg = f"duplicate MCP product {server.product!r}"
                raise ValueError(msg)
            seen.add(server.product)
        return self

    def headers(self) -> dict[str, str]:
        """Build the default outbound headers, before per-server overrides."""
        return self.headers_for(None)

    def headers_for(self, server: McpServerConfig | None) -> dict[str, str]:
        """Headers for *server*, falling back to the shared credential."""
        header = (server.auth_header if server and server.auth_header else None) or self.auth_header
        token = (
            server.auth_token
            if server is not None and server.auth_token is not None
            else self.auth_token
        )
        if token is None:
            return {}
        return {header: token.get_secret_value()}

    def timeout_seconds_for(self, server: McpServerConfig) -> int:
        """Connect/write timeout for *server*."""
        return server.timeout_seconds or self.timeout_seconds

    def sse_read_timeout_seconds_for(self, server: McpServerConfig) -> int:
        """SSE read timeout for *server*."""
        return server.sse_read_timeout_seconds or self.sse_read_timeout_seconds

    def endpoint(self, product: str) -> str | None:
        """Return the MCP endpoint for *product*, or ``None`` if unknown."""
        for server in self.servers:
            if server.product == product:
                return server.url
        return None

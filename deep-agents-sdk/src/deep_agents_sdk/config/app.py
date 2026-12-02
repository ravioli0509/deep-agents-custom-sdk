"""Top-level application configuration."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from deep_agents_sdk.config.agent import AgentConfig
from deep_agents_sdk.config.cache import CacheConfig
from deep_agents_sdk.config.file_processing import FileProcessingSettings
from deep_agents_sdk.config.mcp import McpConfig
from deep_agents_sdk.config.model import ModelConfig
from deep_agents_sdk.config.server import ServerConfig
from deep_agents_sdk.config.subagents import SubagentConfig
from deep_agents_sdk.config.web import WebSettings


class AppConfig(BaseModel):
    """Everything the composition root needs to build the agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(..., min_length=1, description="Service name.")
    env: str = Field(..., min_length=1, description="Deployment environment label.")
    model: ModelConfig
    mcp: McpConfig
    agent: AgentConfig
    server: ServerConfig = Field(default_factory=ServerConfig)
    subagents: SubagentConfig = Field(default_factory=SubagentConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    files: FileProcessingSettings = Field(default_factory=FileProcessingSettings)
    web: WebSettings = Field(default_factory=WebSettings)

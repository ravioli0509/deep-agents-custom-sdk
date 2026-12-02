"""Publish the visualizer's chart spec to the shared ``charts`` channel."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware.types import AgentMiddleware
from langgraph.runtime import Runtime

from deep_agents_sdk.models import CHARTS_KEY, ChartSpec, CustomDeepAgentState
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


class ChartCaptureMiddleware(AgentMiddleware[CustomDeepAgentState, Any, Any]):
    """Copy the visualizer's structured response into state."""

    state_schema = CustomDeepAgentState

    async def aafter_agent(
        self, state: CustomDeepAgentState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Write only this turn's chart. The channel merges, so earlier ones stay."""
        structured = state.get("structured_response")
        if not isinstance(structured, ChartSpec):
            return None
        logger.info(
            "Captured chart: kind=%s series=%d points=%d",
            structured.kind,
            len(structured.series),
            sum(len(series.points) for series in structured.series),
        )
        return {CHARTS_KEY: [structured]}

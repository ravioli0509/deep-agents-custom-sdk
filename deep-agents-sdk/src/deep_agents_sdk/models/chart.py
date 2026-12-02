"""A chart as data. The client draws it; the agent never does."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CHART_KIND = "chart"
"""The ``kind`` of the A2A data part a chart travels in."""


class ChartPoint(BaseModel):
    """One value on a series."""

    model_config = ConfigDict(extra="forbid")

    x: str = Field(
        default="",
        description="The category or the ISO date, e.g. '2026-04' or '旅費交通費'.",
    )
    y: float = Field(default=0, description="The value, in the series' unit.")


class ChartSeries(BaseModel):
    """One named line, bar group, or pie."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="", description="What the series is, e.g. '売上'.")
    points: list[ChartPoint] = Field(
        default_factory=list,
        description="At most 60 points. Every one is copied from the evidence or an attachment.",
    )


class ChartSpec(BaseModel):
    """What to draw, and nothing about how."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", description="One short line.")
    kind: Literal["bar", "line", "area", "pie", "scatter"] = Field(
        default="bar",
        description=(
            "line or area for change over time, bar to compare categories, "
            "pie only for parts of one whole, scatter for two measures."
        ),
    )
    x_label: str = Field(default="", description="What the x axis is. Empty for a pie.")
    y_label: str = Field(default="", description="What the y axis is, with its unit.")
    series: list[ChartSeries] = Field(default_factory=list)
    caption: str = Field(
        default="",
        description="One sentence on what to notice, or what was left out and why.",
    )

    def to_part_data(self) -> dict[str, Any]:
        """Render as an A2A data part: ``{"kind": "chart", "chart": {...}}``.

        The spec is nested because it has a ``kind`` of its own (``line``, ``bar``).
        """
        return {"kind": CHART_KIND, "chart": self.model_dump(mode="json")}

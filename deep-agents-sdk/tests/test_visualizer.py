"""The optional visualizer subagent: off by default, a chart spec out, no tools."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage

from deep_agents_sdk.config import SubagentConfig
from deep_agents_sdk.integrations.deepagents import prompts
from deep_agents_sdk.integrations.deepagents.charts import ChartCaptureMiddleware
from deep_agents_sdk.integrations.deepagents.middleware import UsageLedger
from deep_agents_sdk.integrations.deepagents.stream import stream_events
from deep_agents_sdk.integrations.deepagents.subagents import VISUALIZER, build_subagents
from deep_agents_sdk.models import (
    CHART_KIND,
    CHARTS_KEY,
    ChartPoint,
    ChartSeries,
    ChartSpec,
    StreamChart,
    StreamComplete,
    StreamThought,
)
from deep_agents_sdk.models.agent_state import _union

CHART = ChartSpec(
    title="月次売上",
    kind="line",
    y_label="円",
    series=[ChartSeries(name="売上", points=[ChartPoint(x="2026-04", y=100)])],
)


@pytest.fixture(autouse=True)
def _empty_agent_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An agent with no prompt of its own, so the SDK's default is what is used."""
    monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)
    prompts.clear_prompt_cache()
    yield
    prompts.clear_prompt_cache()


def _build(config: SubagentConfig):
    return build_subagents(config=config, read_tools=[], tool_catalog="")


class TestConfig:
    @pytest.mark.unit
    def test_it_is_off_by_default(self):
        config = SubagentConfig(investigator=False, mutator=False)

        assert SubagentConfig().visualizer is False
        assert config.visualizer is False
        assert _build(config) == []

    @pytest.mark.unit
    def test_it_alone_counts_as_a_subagent(self):
        assert SubagentConfig(investigator=False, mutator=False, visualizer=True).any_enabled


class TestSpec:
    @pytest.mark.unit
    def test_it_has_no_tools_and_returns_a_chart_spec(self):
        specs = _build(SubagentConfig(investigator=False, mutator=False, visualizer=True))

        assert [s["name"] for s in specs] == [VISUALIZER]
        spec = specs[0]
        assert spec["tools"] == []
        assert spec["response_format"] is ChartSpec
        assert "chart" in spec["description"]

    @pytest.mark.unit
    def test_it_is_bounded_and_publishes_its_chart(self):
        spec = _build(SubagentConfig(investigator=False, mutator=False, visualizer=True))[0]
        middleware = spec["middleware"]

        limit = next(m for m in middleware if isinstance(m, ModelCallLimitMiddleware))
        assert limit.run_limit == 2
        assert any(isinstance(m, ChartCaptureMiddleware) for m in middleware)

    @pytest.mark.unit
    def test_an_agents_own_prompt_beats_the_default(self, tmp_path: Path):
        (tmp_path / "visualizer.md").write_text("---\ndescription: mine\n---\nDraw it.")
        prompts.clear_prompt_cache()

        spec = _build(SubagentConfig(investigator=False, mutator=False, visualizer=True))[0]

        assert spec["description"] == "mine"
        assert spec["system_prompt"] == "Draw it."

    @pytest.mark.unit
    def test_a_prompt_with_no_default_still_fails_when_missing(self):
        with pytest.raises(FileNotFoundError):
            prompts.render_prompt("no-such-prompt")


class TestCapture:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_only_a_chart_spec_is_published(self):
        middleware = ChartCaptureMiddleware()

        assert await middleware.aafter_agent({"structured_response": CHART}, None) == {
            CHARTS_KEY: [CHART]
        }
        assert await middleware.aafter_agent({"structured_response": "text"}, None) is None
        assert await middleware.aafter_agent({}, None) is None

    @pytest.mark.unit
    def test_the_channel_merges_and_drops_repeats(self):
        other = CHART.model_copy(update={"title": "別"})

        assert _union([CHART], [CHART, other]) == [CHART, other]

    @pytest.mark.unit
    def test_it_serialises_as_a_data_part(self):
        data = CHART.to_part_data()

        assert data["kind"] == CHART_KIND
        assert data["chart"]["kind"] == "line"
        assert data["chart"]["series"][0]["points"] == [{"x": "2026-04", "y": 100.0}]
        assert ChartSpec.model_validate(data["chart"]) == CHART


async def _events(items: list) -> list:
    async def source():
        for item in items:
            yield item

    return [e async for e in stream_events(source(), usage=UsageLedger())]


class TestStream:
    SUB = ("tools:abc",)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_subagents_chart_becomes_one_event(self):
        events = await _events(
            [
                (
                    self.SUB,
                    "updates",
                    {"ChartCaptureMiddleware.after_agent": {CHARTS_KEY: [CHART]}},
                ),
                # The same chart surfaced again, e.g. by a retry.
                (
                    self.SUB,
                    "updates",
                    {"ChartCaptureMiddleware.after_agent": {CHARTS_KEY: [CHART]}},
                ),
            ]
        )

        assert [e for e in events if isinstance(e, StreamChart)] == [StreamChart(chart=CHART)]
        assert isinstance(events[-1], StreamComplete)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_charts_from_earlier_turns_are_not_replayed(self):
        # The coordinator's copy of the channel carries every chart in the thread.
        events = await _events([((), "updates", {"tools": {CHARTS_KEY: [CHART]}})])

        assert [e for e in events if isinstance(e, StreamChart)] == []

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_delegating_to_it_shows_progress(self):

        call = {"name": "task", "args": {"subagent_type": VISUALIZER}, "id": "c1"}
        events = await _events(
            [((), "updates", {"model": {"messages": [AIMessage("", tool_calls=[call])]}})]
        )

        thoughts = [e.display_name for e in events if isinstance(e, StreamThought)]
        assert thoughts == ["グラフを作成しています"]

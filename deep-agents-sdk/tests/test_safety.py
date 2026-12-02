"""Runtime safety: plan-bound writes, budgets, fail-closed unknown tools."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import SecretStr
from tool_fixtures import mcp_tool

from deep_agents_sdk.config import AgentConfig, SubagentConfig
from deep_agents_sdk.config.model import ModelConfig
from deep_agents_sdk.integrations.deepagents import builder
from deep_agents_sdk.integrations.deepagents.change_set import SUBMIT_CHANGE_SET_TOOL, _apply
from deep_agents_sdk.integrations.deepagents.middleware import (
    ChangeSetValidationMiddleware,
    PlanBoundGuard,
    UsageLedger,
)
from deep_agents_sdk.integrations.deepagents.safety import budget_violations
from deep_agents_sdk.integrations.mcp.client import MCPClientRouter
from deep_agents_sdk.integrations.mcp.context import mcp_router_scope
from deep_agents_sdk.integrations.mcp.errors import MCPToolError, MCPUnavailableError
from deep_agents_sdk.models import Change, PlanBudget, SafetyPolicy

_CREATE = mcp_tool("createItem", "create")
_UPDATE = mcp_tool("updateItem", "update")
_DELETE = mcp_tool("deleteItem", "delete")
_TOOLS = {tool.name: tool for tool in (_CREATE, _UPDATE, _DELETE)}


def _model_config() -> ModelConfig:
    return ModelConfig(api_key=SecretStr("sk-ant-test"), anthropic_model_id="claude-sonnet-5")


class TestPlanBudgets:
    @pytest.mark.unit
    def test_max_changes_is_enforced_in_code(self):
        changes = [
            Change(tool_name=_CREATE.name, arguments={}),
            Change(tool_name=_CREATE.name, arguments={"n": 2}),
        ]

        errors = budget_violations(changes, _TOOLS, budget=PlanBudget(max_changes=1))

        assert errors == ["plan exceeds max_changes (1): 2"]

    @pytest.mark.unit
    def test_each_kind_is_capped_on_its_own(self):
        changes = [
            Change(tool_name=_CREATE.name, arguments={}),
            Change(tool_name=_UPDATE.name, arguments={"id": "1"}),
            Change(tool_name=_UPDATE.name, arguments={"id": "2"}),
            Change(tool_name=_DELETE.name, arguments={"id": "3"}),
        ]
        budget = PlanBudget(max_creates=5, max_updates=1, max_deletes=1)

        errors = budget_violations(changes, _TOOLS, budget=budget)

        assert errors == ["plan exceeds max_updates (1): 2 update"]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_over_budget_plans_never_reach_approval(self):
        middleware = ChangeSetValidationMiddleware(
            tools=[_CREATE], policy=SafetyPolicy(budgets=PlanBudget(max_changes=1))
        )
        call = {
            "name": SUBMIT_CHANGE_SET_TOOL,
            "args": {
                "changes": [
                    {"tool_name": _CREATE.name, "arguments": {}},
                    {"tool_name": _CREATE.name, "arguments": {"n": 2}},
                ]
            },
            "id": "c1",
        }

        errors = await middleware._errors(
            ModelResponse(result=[AIMessage(content="", tool_calls=[call])])
        )

        assert "max_changes" in errors[0]


class TestPlanBoundChangeSet:
    @pytest.mark.unit
    def test_writes_are_change_set_items_not_coordinator_tools(self, monkeypatch):
        captured: dict = {}
        monkeypatch.setattr(
            builder, "create_deep_agent", lambda **kw: captured.update(kw) or MagicMock()
        )
        read = mcp_tool("getStock", "read")

        builder.build_agent(
            tools=[read, _CREATE],
            mutating=frozenset({_CREATE.name}),
            model_config=_model_config(),
            agent_config=AgentConfig(mutations="change_set"),
            subagent_config=SubagentConfig(investigator=False, mutator=False),
            system_prompt="x",
            usage=UsageLedger(),
            mutation_attempts=[],
            checkpointer=MagicMock(),
        )

        names = [tool.name for tool in captured["tools"]]
        assert _CREATE.name not in names
        assert SUBMIT_CHANGE_SET_TOOL in names
        assert captured["interrupt_on"] == {SUBMIT_CHANGE_SET_TOOL: True}
        submit = next(tool for tool in captured["tools"] if tool.name == SUBMIT_CHANGE_SET_TOOL)
        enum = submit.args["changes"]["items"]["properties"]["tool_name"]["enum"]
        assert enum == [_CREATE.name]
        assert any(isinstance(item, PlanBoundGuard) for item in captured["middleware"])

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_side_channel_write_is_refused(self):
        middleware = PlanBoundGuard(writes=frozenset({"github__create_issue"}))
        dispatched = False

        async def handler(_request: object) -> str:
            nonlocal dispatched
            dispatched = True
            return "DISPATCHED"

        class _Call:
            def __init__(self) -> None:
                self.tool_call = {
                    "name": "github__create_issue",
                    "args": {"title": "x"},
                    "id": "t1",
                }

        result = await middleware.awrap_tool_call(_Call(), handler)  # type: ignore[arg-type]
        assert dispatched is False
        assert isinstance(result, ToolMessage)
        assert "approved change plan" in result.content


class TestDispatch:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_an_mcp_write_goes_to_its_server(self):
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(return_value='{"id": "item-1"}')

        with mcp_router_scope(router):
            outcome = await _apply(Change(tool_name=_CREATE.name, arguments={}), _TOOLS, {})

        assert outcome.status == "applied"
        assert outcome.record_id == "item-1"
        router.invoke.assert_awaited_once_with("inventory", "createItem", {})

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_rejected_mcp_write_is_failed_not_applied(self):
        # The wrapped tool would return the error as text; the change set must see it.
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(side_effect=MCPToolError("name is required"))

        with mcp_router_scope(router):
            outcome = await _apply(Change(tool_name=_CREATE.name, arguments={}), _TOOLS, {})

        assert outcome.status == "failed"
        assert "name is required" in outcome.detail

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_lost_connection_is_uncertain_and_never_resent(self):
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(side_effect=MCPUnavailableError("connection reset"))
        ledger: dict[str, str] = {}
        change = Change(tool_name=_CREATE.name, arguments={})

        with mcp_router_scope(router):
            first = await _apply(change, _TOOLS, ledger)
            again = await _apply(change, _TOOLS, ledger)

        assert first.status == "uncertain"
        assert again.status == "skipped"
        assert router.invoke.await_count == 1

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_plain_langchain_write_is_invoked_directly(self):
        caller = AsyncMock(return_value="opened")
        tool = StructuredTool.from_function(
            coroutine=caller,
            name="github__create_issue",
            description="d",
            args_schema={"type": "object", "properties": {"title": {"type": "string"}}},
            infer_schema=False,
        )

        outcome = await _apply(
            Change(tool_name=tool.name, arguments={"title": "bug"}), {tool.name: tool}, {}
        )

        assert outcome.status == "applied"
        assert outcome.detail == "opened"
        caller.assert_awaited_once()

"""The plugin contract: what a product agent can add, and what the harness does with it.

A fake handler stands in for a product's drafts, so these tests hold for any
product, not only one product's records.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from tool_fixtures import mcp_tool

from deep_agents_sdk.integrations.deepagents.change_set import (
    _apply,
    _ledger_keys,
    _verify,
    argument_error,
    change_set_tool,
)
from deep_agents_sdk.integrations.deepagents.cud_plan import plan_changes
from deep_agents_sdk.integrations.deepagents.middleware import ChangeSetValidationMiddleware
from deep_agents_sdk.integrations.mcp import MCPClientRouter
from deep_agents_sdk.integrations.mcp.context import mcp_router_scope
from deep_agents_sdk.models import Change, ChangeOutcome, CudPlan, DraftChange
from deep_agents_sdk.plugin import (
    DEFAULT_PLUGIN,
    DomainPlugin,
    DraftHandler,
    Freshness,
    Plan,
    ProgressLabels,
    handler_for,
    matches_tool,
)

SDK_ROOT = Path(__file__).resolve().parents[1] / "src" / "deep_agents_sdk"
TOOL = "inventory__postOrders"
_DRAFT_SCHEMA = {
    "type": "object",
    "required": ["supplier", "amount"],
    "properties": {"supplier": {"type": "string"}, "amount": {"type": "integer"}},
}


def _spec(name: str = "postOrders"):
    return mcp_tool(name, "create", schema={"type": "object", "required": ["supplier_id"]})


class _Orders:
    """Orders drafted by supplier name; resolved to an id here."""

    tool = "postOrders"
    schema = _DRAFT_SCHEMA
    note = "\n\nAn order names its supplier, not its id."
    purpose_note = ""
    check_label = "発注を確認しています"

    def __init__(self, found: set[str] | None = None, world: dict[str, str] | None = None) -> None:
        self.checked: list[Any] = []
        self.verified: list[Any] = []
        self._found = found or set()
        self.world = dict(world or {})

    async def resolve(self, draft: dict[str, Any], index: int):
        if draft["supplier"] == "unknown":
            return None, [f"change {index + 1}: no supplier named 'unknown'"]
        return {"supplier_id": f"id-{draft['supplier']}", "amount": draft["amount"]}, []

    async def check(self, resolved: Sequence[tuple[int, dict[str, Any], dict[str, Any]]]):
        self.checked.extend(resolved)
        return [f"change {i + 1}: duplicate" for i, args, _ in resolved if args["amount"] == 999]

    async def verify(self, created: Sequence[tuple[int, dict[str, Any], str]]):
        self.verified.extend(created)
        return {record for _, _, record in created if record in self._found}, ""

    async def assume(self, resolved: Sequence[tuple[int, dict[str, Any], dict[str, Any]]]):
        return {index: dict(self.world) for index, _, _ in resolved}

    async def stale(
        self,
        assumed: dict[str, str],
        resolved: dict[str, Any],
        draft: dict[str, Any],
        index: int,
    ):
        if dict(assumed) != dict(self.world):
            return "supplier record changed since the plan was checked"
        return None


def _change(supplier: str = "acme", amount: int = 100) -> Change:
    return Change(tool_name=TOOL, arguments={"supplier": supplier, "amount": amount})


class TestContract:
    @pytest.mark.unit
    def test_the_default_adds_nothing(self):
        assert DEFAULT_PLUGIN.plan_model is CudPlan
        assert DEFAULT_PLUGIN.draft_handlers([_spec()]) == []
        assert DEFAULT_PLUGIN.projections() == []

    @pytest.mark.unit
    def test_the_fake_handler_satisfies_the_protocol(self):
        assert isinstance(_Orders(), DraftHandler)
        assert isinstance(_Orders(), Freshness)
        assert isinstance(CudPlan(), Plan)

    @pytest.mark.unit
    def test_a_handler_matches_its_tool_bare_or_prefixed(self):
        handler = _Orders()
        assert matches_tool(TOOL, "postOrders")
        assert handler_for(TOOL, [handler]) is handler
        assert handler_for("inventory__getOrders", [handler]) is None


class TestTheSdkIsProductNeutral:
    @pytest.mark.unit
    def test_no_sdk_module_imports_a_product_agent(self):
        # Agent packages are named <name>_agent (the scaffold's convention).
        offenders = []
        for path in SDK_ROOT.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                offenders += [
                    f"{path.relative_to(SDK_ROOT)}: {name}"
                    for name in names
                    if name.split(".")[0].endswith("_agent")
                ]
        assert offenders == []


class TestChangeSetWithAHandler:
    @pytest.mark.unit
    def test_the_drafted_tool_takes_the_draft_schema_and_the_note(self):
        tool = change_set_tool([_spec()], [_Orders()])
        (branch,) = tool.args["changes"]["items"]["oneOf"]

        assert branch["properties"]["arguments"] == _DRAFT_SCHEMA
        assert "names its supplier" in tool.description

    @pytest.mark.unit
    def test_a_handler_for_an_absent_tool_is_ignored(self):
        tool = change_set_tool([_spec("putOrdersId")], [_Orders()])
        assert "names its supplier" not in tool.description

    @pytest.mark.unit
    def test_a_draft_is_checked_against_the_draft_schema(self):
        specs = {TOOL: _spec()}
        assert argument_error(_change(), specs, handlers=[_Orders()]) is None
        # Without the handler the tool's own schema applies, and the draft fails it.
        assert "supplier_id" in (argument_error(_change(), specs) or "")

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_the_resolved_arguments_are_what_is_sent(self):
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(return_value=json.dumps({"order": {"id": "b-1"}}))

        with mcp_router_scope(router):
            outcome = await _apply(_change(), {TOOL: _spec()}, {}, [_Orders()])

        assert outcome.status == "applied"
        assert outcome.record_id == "b-1"
        assert router.invoke.await_args.args[2] == {"supplier_id": "id-acme", "amount": 100}

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_draft_that_does_not_resolve_is_not_sent(self):
        router = AsyncMock(spec=MCPClientRouter)
        with mcp_router_scope(router):
            outcome = await _apply(_change("unknown"), {TOOL: _spec()}, {}, [_Orders()])

        assert outcome.status == "failed"
        assert "no supplier" in outcome.detail
        router.invoke.assert_not_awaited()

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_created_records_are_verified_by_their_handler(self):
        handler = _Orders(found={"b-1"})
        parsed = [_change(), _change(amount=200), _change(amount=300)]
        outcomes = [
            ChangeOutcome(tool_name=TOOL, status="applied", record_id="b-1"),
            ChangeOutcome(tool_name=TOOL, status="applied", record_id="b-2"),
            ChangeOutcome(tool_name=TOOL, status="applied"),
        ]

        updated, _ = await _verify(parsed, outcomes, [handler])

        assert [o.verified for o in updated] == [True, False, False]
        # No id to look up: never sent to the handler.
        assert [record for _, _, record in handler.verified] == ["b-1", "b-2"]


class TestValidationWithAHandler:
    @staticmethod
    def _response(changes: list[dict[str, Any]]) -> ModelResponse:
        call = {"name": "submit_change_set", "args": {"changes": changes}, "id": "c1"}
        return ModelResponse(result=[AIMessage(content="", tool_calls=[call])])

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_unresolved_drafts_and_the_handlers_checks_go_back_to_the_model(self):
        handler = _Orders()
        middleware = ChangeSetValidationMiddleware(tools={TOOL: _spec()}, handlers=[handler])
        changes = [
            _change().model_dump(),
            _change("unknown").model_dump(),
            _change(amount=999).model_dump(),
        ]

        errors = await middleware._errors(self._response(changes))

        assert errors == ["change 2: no supplier named 'unknown'", "change 3: duplicate"]
        assert [index for index, _, _ in handler.checked] == [0, 2]

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_the_default_plan_expands_into_its_changes(self):
        plan = CudPlan(
            in_scope_count=1,
            changes=[DraftChange(tool_name=TOOL, arguments_json='{"supplier_id": "p"}')],
        )
        middleware = ChangeSetValidationMiddleware(tools={TOOL: _spec()})
        call = {"name": "submit_change_set", "args": {"from_draft": True}, "id": "c1"}
        request = ModelRequest(
            model=None,  # type: ignore[arg-type]
            messages=[HumanMessage(content="go")],
            state={"cud_plan": plan},  # type: ignore[arg-type]
        )

        response, errors = middleware._expand(
            ModelResponse(result=[AIMessage(content="", tool_calls=[call])]), request.state
        )

        assert errors == []
        (message,) = response.result
        assert message.tool_calls[0]["args"] == {
            "changes": [{"tool_name": TOOL, "arguments": {"supplier_id": "p"}}]
        }


class TestDefaultPlan:
    @pytest.mark.unit
    def test_it_has_no_drafts_of_its_own(self):
        plan = CudPlan(changes=[DraftChange(tool_name=TOOL, arguments_json="{}", purpose="p")])
        changes, errors = plan_changes(plan, [TOOL])

        assert errors == []
        assert changes == [{"tool_name": TOOL, "arguments": {}, "purpose": "p"}]
        assert "orders" not in CudPlan.model_fields

    @pytest.mark.unit
    def test_a_custom_plugin_keeps_the_defaults_it_does_not_set(self):
        plugin = DomainPlugin(name="inventory", draft_handlers=lambda reads: [_Orders()])
        assert plugin.plan_model is CudPlan
        assert plugin.labels.drafting == "変更案を作成しています"


class TestFreshness:
    @pytest.mark.unit
    def test_assumed_state_is_not_part_of_the_write_fingerprint(self):
        bare = Change(tool_name=TOOL, arguments={"supplier": "acme", "amount": 100})
        stamped = bare.model_copy(update={"assumed": {"supplier:acme": "v1"}})
        assert bare.fingerprint() == stamped.fingerprint()

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_assumed_state_is_stamped_before_approval(self):
        handler = _Orders(world={"supplier:acme": "v1"})
        middleware = ChangeSetValidationMiddleware(tools={TOOL: _spec()}, handlers=[handler])
        call = {
            "name": "submit_change_set",
            "args": {"changes": [_change().model_dump(exclude={"assumed"})]},
            "id": "c1",
        }

        response, errors = await middleware._stamp(
            ModelResponse(result=[AIMessage(content="", tool_calls=[call])])
        )

        assert errors == []
        assert response.result[0].tool_calls[0]["args"]["changes"][0]["assumed"] == {
            "supplier:acme": "v1"
        }

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_stale_record_is_not_written(self):
        handler = _Orders(world={"supplier:acme": "v2"})
        router = AsyncMock(spec=MCPClientRouter)
        change = _change().model_copy(update={"assumed": {"supplier:acme": "v1"}})

        with mcp_router_scope(router):
            outcome = await _apply(change, {TOOL: _spec()}, {}, [handler])

        assert outcome.status == "stale"
        assert "changed since the plan" in outcome.detail
        router.invoke.assert_not_awaited()


class TestLedgerKeys:
    @pytest.mark.unit
    def test_identical_changes_in_one_submission_get_distinct_keys(self):
        keys = _ledger_keys([_change(), _change(), _change(amount=5), _change()])

        assert len(set(keys)) == 4
        # The first of each distinct change keeps its plain fingerprint.
        assert keys[0] == _change().fingerprint()
        assert keys[2] == _change(amount=5).fingerprint()

    @pytest.mark.unit
    def test_a_resubmitted_set_gets_the_same_keys(self):
        assert _ledger_keys([_change(), _change()]) == _ledger_keys([_change(), _change()])

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_repeated_write_is_sent_and_a_resubmission_is_replayed(self):
        router = AsyncMock(spec=MCPClientRouter)
        router.invoke = AsyncMock(return_value=json.dumps({"order": {"id": "b-1"}}))
        parsed = [_change(), _change()]
        keys = _ledger_keys(parsed)
        ledger: dict[str, str] = {}

        with mcp_router_scope(router):
            first = [
                await _apply(c, {TOOL: _spec()}, ledger, [_Orders()], i, ledger_key=k)
                for i, (c, k) in enumerate(zip(parsed, keys, strict=True))
            ]
            again = [
                await _apply(c, {TOOL: _spec()}, ledger, [_Orders()], i, ledger_key=k)
                for i, (c, k) in enumerate(zip(parsed, keys, strict=True))
            ]

        assert [o.status for o in first] == ["applied", "applied"]
        assert [o.status for o in again] == ["replayed", "replayed"]
        assert router.invoke.await_count == 2


class TestProgressLabels:
    @pytest.mark.unit
    def test_write_progress_labels_are_overridable(self):
        labels = ProgressLabels(registering="Saving {done} of {total}")

        assert labels.registering.format(done=2, total=7) == "Saving 2 of 7"

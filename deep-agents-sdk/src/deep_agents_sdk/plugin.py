"""What a product agent adds to the harness."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from deep_agents_sdk.models import CudPlan


def matches_tool(name: str, suffix: str) -> bool:
    """Whether *name* is the MCP tool *suffix*, with or without a product prefix."""
    return name == suffix or name.endswith(f"__{suffix}")


@runtime_checkable
class DraftHandler(Protocol):
    """A write the model drafts in labels, resolved to real arguments in code."""

    tool: str
    schema: dict[str, Any]
    note: str
    purpose_note: str
    check_label: str

    async def resolve(
        self, draft: dict[str, Any], index: int
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """Resolve one draft to the tool's arguments."""
        ...

    async def check(
        self, resolved: Sequence[tuple[int, dict[str, Any], dict[str, Any]]]
    ) -> list[str]:
        """Check a whole batch before the user is asked to approve it."""
        ...

    async def verify(
        self, created: Sequence[tuple[int, dict[str, Any], str]]
    ) -> tuple[set[str], str]:
        """Read back records the batch created."""
        ...


@runtime_checkable
class Freshness(Protocol):
    """Optional re-read of records a write assumed, just before it runs."""

    async def assume(
        self, resolved: Sequence[tuple[int, dict[str, Any], dict[str, Any]]]
    ) -> dict[int, dict[str, str]]:
        """Fingerprint the records each change assumes, keyed by change index."""
        ...

    async def stale(
        self,
        assumed: Mapping[str, str],
        resolved: dict[str, Any],
        draft: dict[str, Any],
        index: int,
    ) -> str | None:
        """Re-read those records. Return why they drifted, or ``None`` if still current."""
        ...


@runtime_checkable
class Plan(Protocol):
    """The mutator's plan, as the harness reads it."""

    in_scope_count: int

    @property
    def changes(self) -> Sequence[Any]:
        """Writes the mutator drafted, in order."""
        ...

    @property
    def held(self) -> Sequence[Any]:
        """In-scope items that still need the user's decision."""
        ...

    def drafted_changes(self, tools: Collection[str]) -> tuple[list[dict[str, Any]], list[str]]:
        """Render the plan's product-specific drafts as ``submit_change_set`` changes."""
        ...


@dataclass(frozen=True)
class ProgressLabels:
    """What the user sees while the agent works."""

    investigating: str = "情報を調べています"
    drafting: str = "変更案を作成しています"
    visualizing: str = "グラフを作成しています"
    submitting: str = "登録内容を検証しています"
    asking: str = "選択を待っています"
    drafted_marker: str = '"tool_name"'
    drafted: str = "変更案 {count}件 作成済み"
    checking_latest: str = "登録前に最新データを確認しています"
    registering: str = "登録しています {done}/{total}件"
    verifying: str = "登録結果を確認しています"


def _no_handlers(_reads: Sequence[BaseTool]) -> list[DraftHandler]:
    return []


def _no_middleware() -> list[AgentMiddleware]:
    return []


@dataclass(frozen=True)
class DomainPlugin:
    """A product agent's domain code, plugged into the harness."""

    name: str
    draft_handlers: Callable[[Sequence[BaseTool]], list[DraftHandler]] = _no_handlers
    plan_model: type[BaseModel] = CudPlan
    projections: Callable[[], list[AgentMiddleware]] = _no_middleware
    labels: ProgressLabels = field(default_factory=ProgressLabels)


DEFAULT_PLUGIN = DomainPlugin(name="default")


def handler_for(tool_name: str, handlers: Sequence[DraftHandler]) -> DraftHandler | None:
    """Find the handler that drafts *tool_name*."""
    return next((h for h in handlers if matches_tool(tool_name, h.tool)), None)


def freshness_of(handler: object) -> Freshness | None:
    """Return *handler* if it can snapshot records and re-read them at execute."""
    if isinstance(handler, Freshness):
        return handler
    return None

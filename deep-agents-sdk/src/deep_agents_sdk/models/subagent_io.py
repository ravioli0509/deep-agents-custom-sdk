"""Structured results subagents return to the coordinator."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Identifier(BaseModel):
    """One opaque id, as a name/value pair."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="", description="What the id is, e.g. 'page_id', 'warehouse_id'.")
    value: str = Field(default="", description="The id copied verbatim from tool output.")


class EvidenceItem(BaseModel):
    """One fact the investigator established from tool output."""

    model_config = ConfigDict(extra="forbid")

    fact: str = Field(
        default="", description="What was established, in one short sentence. Labels, not ids."
    )
    source_tool: str = Field(default="", description="Tool whose output this came from.")
    identifiers: list[Identifier] = Field(
        default_factory=list,
        description=(
            "Opaque ids the coordinator will need verbatim, e.g. "
            "[{'name': 'term_id', 'value': 'term-fy2026'}]. Copy exactly; never abbreviate."
        ),
    )


class OpenQuestion(BaseModel):
    """Something the investigator could not settle from the data it read."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(default="", description="What remains unresolved.")
    candidates: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct candidates found, when a label matched more than one "
            "record. The coordinator must ask the user to choose; neither the "
            "investigator nor the coordinator may pick."
        ),
    )


class InvestigationEvidence(BaseModel):
    """What the investigator learned, bounded for the coordinator's context."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        default="",
        description="One short sentence. Do not repeat the evidence items or restate tool output.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description=(
            "Established facts with provenance: only what the question asked, one short item each."
        ),
    )
    open_questions: list[OpenQuestion] = Field(
        default_factory=list,
        description="Unresolved points. Non-empty means the goal is not yet answerable.",
    )
    tools_called: list[str] = Field(
        default_factory=list, description="Tools the investigator actually called."
    )


class DraftChange(BaseModel):
    """A write in its tool's own arguments: a create, an update, or a bulk action."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(default="", description="A write tool from the catalog.")
    arguments_json: str = Field(
        default="",
        description=(
            "That tool's arguments as one JSON object, matching its schema. Ids "
            "come from the evidence only."
        ),
    )
    purpose: str = Field(default="", description="One sentence shown on the approval card.")
    source: str = Field(default="", description="Where it comes from.")


class HeldItem(BaseModel):
    """An in-scope transaction that is not drafted yet, and why."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(default="", description="File and page or row, so the user can check it.")
    date: str = Field(default="", description="Transaction date.")
    description: str = Field(default="", description="What the transaction is.")
    amount: int = Field(default=0, description="Yen.")
    recommendation: str = Field(default="", description="The entry you would suggest.")
    reason: str = Field(default="", description="What is unresolved.")


class CudPlan(BaseModel):
    """Every write the request calls for, drafted for one approval."""

    model_config = ConfigDict(extra="forbid")

    in_scope_count: int = Field(
        default=0,
        description="How many items are in scope. Equals changes + held.",
    )
    changes: list[DraftChange] = Field(
        default_factory=list, description="Writes ready to run, in order."
    )
    held: list[HeldItem] = Field(
        default_factory=list, description="In-scope items that need the user's decision."
    )
    excluded: list[str] = Field(
        default_factory=list,
        description="Material left out and why, e.g. documents outside the requested month.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Anything the user must know, e.g. a rule that contradicts the data.",
    )

    def drafted_changes(self, _tools: Collection[str]) -> tuple[list[dict[str, Any]], list[str]]:
        """Return no drafted changes: every write here is in ``changes``."""
        return [], []

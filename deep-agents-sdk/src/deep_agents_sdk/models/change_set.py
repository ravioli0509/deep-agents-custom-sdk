"""A batch of mutations proposed as one reviewable unit."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Change(BaseModel):
    """One mutating tool call awaiting approval."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(default="", description="Mutating tool to call.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Fully resolved arguments. Shown to the user verbatim.",
    )
    purpose: str = Field(
        default="",
        description="One sentence in the user's language describing the effect.",
    )
    assumed: dict[str, str] = Field(
        default_factory=dict,
        description="Fingerprints of records this write assumed, captured before approval.",
    )

    def fingerprint(self) -> str:
        """Stable identity for this exact call, for the write ledger."""
        canonical = json.dumps(
            {"tool": self.tool_name, "args": self.arguments},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class ChangeOutcome(BaseModel):
    """What happened to one change."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    status: Literal["applied", "replayed", "failed", "skipped", "uncertain", "stale"] = "applied"
    detail: str = Field(default="", description="Tool result, or the reason it did not run.")
    record_id: str = Field(default="", description="Id the write returned, when it returned one.")
    verified: bool | None = Field(
        default=None,
        description=(
            "Whether a read-back found the created record. None when the write is not "
            "verified this way; False means it reported success but was not found yet."
        ),
    )


class ChangeSetResult(BaseModel):
    """The outcome of executing an approved change set."""

    model_config = ConfigDict(extra="forbid")

    outcomes: list[ChangeOutcome] = Field(default_factory=list)
    verification: str = Field(
        default="", description="Why a read-back could not confirm the writes, when it could not."
    )

    @property
    def applied(self) -> int:
        """How many changes actually took effect this turn."""
        return sum(1 for o in self.outcomes if o.status == "applied")

    @property
    def failed(self) -> int:
        """How many changes failed."""
        return sum(1 for o in self.outcomes if o.status == "failed")

    @property
    def uncertain(self) -> int:
        """How many writes may or may not have taken effect."""
        return sum(1 for o in self.outcomes if o.status == "uncertain")

    @property
    def stale(self) -> int:
        """How many writes were withheld because the records they assumed had moved."""
        return sum(1 for o in self.outcomes if o.status == "stale")

    @property
    def unverified(self) -> int:
        """How many writes reported success but were not found on read-back."""
        return sum(1 for o in self.outcomes if o.status == "applied" and o.verified is False)

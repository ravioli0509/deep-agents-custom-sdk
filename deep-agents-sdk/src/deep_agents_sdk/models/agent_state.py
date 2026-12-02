"""Graph state shared between the coordinator and its subagents."""

from __future__ import annotations

from typing import Annotated, Any, NotRequired

from deepagents import DeepAgentState
from pydantic import BaseModel

from deep_agents_sdk.models.chart import ChartSpec
from deep_agents_sdk.models.file_processing import AttachmentText
from deep_agents_sdk.models.subagent_io import InvestigationEvidence

EVIDENCE_KEY = "evidence"
COMMITTED_WRITES_KEY = "committed_writes"
ATTACHMENT_TEXTS_KEY = "attachment_texts"
USER_TURN_KEY = "user_turn"
CUD_PLAN_KEY = "cud_plan"
CHARTS_KEY = "charts"
# False clears last turn's plan. None does not: an idle subagent writes None back.
RESET_CUD_PLAN = False
# False clears last turn's findings. A new user message starts a new investigation.
RESET_EVIDENCE = False


def _latest(_current: Any, update: Any) -> Any:
    """Keep the newest value. Parallel write-backs carry the same one."""
    return update


def _union(current: list[Any] | None, update: list[Any] | None) -> list[Any]:
    """Merge lists, keeping order and dropping repeats."""
    merged = list(current or [])
    merged.extend(item for item in update or [] if item not in merged)
    return merged


def _evidence_list(current: list[Any] | None, update: list[Any] | bool | None) -> list[Any]:
    """Append findings; False clears them at the start of a new user turn."""
    if update is RESET_EVIDENCE:
        return []
    return _union(current, update if isinstance(update, list) else None)


def _merge(current: dict[str, str] | None, update: dict[str, str] | None) -> dict[str, str]:
    """Merge dicts; later keys win. The write ledger only ever grows."""
    return {**(current or {}), **(update or {})}


def _plan(current: BaseModel | None, update: BaseModel | bool | None) -> BaseModel | None:
    """Keep a plan against an empty write-back; clear it only on reset."""
    if current is RESET_CUD_PLAN:
        current = None
    if update is RESET_CUD_PLAN:
        return None
    if update is None:
        return current
    return update  # type: ignore[return-value]  # bool handled above


class CustomDeepAgentState(DeepAgentState):
    """Coordinator state plus the channels its subagents share."""

    evidence: NotRequired[Annotated[list[InvestigationEvidence], _evidence_list]]
    committed_writes: NotRequired[Annotated[dict[str, str], _merge]]
    attachment_texts: NotRequired[Annotated[list[AttachmentText], _latest]]
    user_turn: NotRequired[Annotated[list[Any] | str, _latest]]
    charts: NotRequired[Annotated[list[ChartSpec], _union]]
    cud_plan: NotRequired[Annotated[BaseModel | None, _plan]]

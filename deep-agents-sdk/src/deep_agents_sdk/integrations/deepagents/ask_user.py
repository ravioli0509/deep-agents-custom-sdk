"""The ``ask_user`` tool: pause for a pick-list, then return the chosen labels."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from deep_agents_sdk.models.choice import CHOICE_INTERRUPT_KIND

ASK_USER_TOOL = "ask_user"

_DESCRIPTION = """Ask the user to choose from a short list of options.

Use this when a label matches more than one record, or a held item needs a
decision. Pass the candidate labels. Do not pick one yourself. Do not ask
this question in prose — the user sees a pick-list, not your message.

This returns the chosen label or labels. Use them verbatim. Do not submit a
change set until every open choice is settled.

Call this with at least two distinct options. One question per call."""


class AskUserInput(BaseModel):
    """Arguments the coordinator passes to ``ask_user``."""

    question: str = Field(..., min_length=1, description="What the user must decide.")
    options: list[str] = Field(
        ...,
        min_length=2,
        description="Distinct labels to pick from, copied from evidence candidates.",
    )
    allow_multiple: bool = Field(
        default=False,
        description="Set true only when more than one option may be chosen.",
    )


def _clean_options(options: list[str]) -> list[str]:
    """Drop blanks and duplicates, keeping first-seen order."""
    seen: set[str] = set()
    labels: list[str] = []
    for raw in options:
        label = str(raw).strip()
        if not label or label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


def _id_list(raw: Any) -> list[str]:
    """Normalise a resume value to option ids (or labels)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item)]
    if isinstance(raw, dict):
        selected = raw.get("selected") or raw.get("option-ids") or []
        if isinstance(selected, list):
            return [str(item) for item in selected if str(item)]
    return []


def labels_from_resume(options: list[dict[str, str]], raw: Any) -> list[str]:
    """Map resume ids (or labels) back to the option labels shown to the user."""
    by_id = {item["id"]: item["label"] for item in options}
    labels = list(by_id.values())
    chosen: list[str] = []
    seen: set[str] = set()
    for item in _id_list(raw):
        label = by_id.get(item, item if item in labels else "")
        if not label or label in seen:
            continue
        seen.add(label)
        chosen.append(label)
    return chosen


def ask_user(question: str, options: list[str], allow_multiple: bool = False) -> str:
    """Pause the turn until the user picks, then return the chosen label(s)."""
    labels = _clean_options(options)
    if len(labels) < 2:
        return "ask_user needs at least two distinct options."
    payload = {
        "kind": CHOICE_INTERRUPT_KIND,
        "question": question.strip(),
        "options": [{"id": str(index), "label": label} for index, label in enumerate(labels)],
        "allow_multiple": allow_multiple,
    }
    chosen = labels_from_resume(payload["options"], interrupt(payload))
    if not chosen:
        return "The user did not choose an option."
    if not allow_multiple:
        return chosen[0]
    return "\n".join(chosen)


def ask_user_tool() -> StructuredTool:
    """Build the coordinator's pick-list tool."""
    return StructuredTool.from_function(
        func=ask_user,
        name=ASK_USER_TOOL,
        description=_DESCRIPTION,
        args_schema=AskUserInput,
    )

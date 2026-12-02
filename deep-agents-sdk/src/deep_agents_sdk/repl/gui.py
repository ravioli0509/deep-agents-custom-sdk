"""Browser chat for any A2A agent: ``python -m deep_agents_sdk gui``.

A small local server. It serves one page and relays each turn to the agent over
A2A, streaming the reply, progress lines, and approval prompts back as
server-sent events. All wire handling is :mod:`deep_agents_sdk.repl.wire`.
"""

from __future__ import annotations

import contextlib
import json
import uuid
import webbrowser
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from a2a.client import A2ACardResolver, Client, ClientConfig, ClientFactory
from a2a.types import SendMessageRequest, TaskState
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from deep_agents_sdk.repl.wire import (
    ChartReceived,
    Progress,
    StepUpdate,
    TaskStarted,
    TextChunk,
    TurnEnded,
    choice_reply_parts,
    consent_reply_parts,
    project,
    state_label,
    user_message,
)
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_PAGE = Path(__file__).with_name("gui.html")


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class GuiBackend:
    """One agent connection shared by every browser tab."""

    def __init__(self, url: str) -> None:
        """Remember the agent URL. The connection opens on first use."""
        self.url = url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(600.0))
        self._client: Client | None = None
        self.card: dict[str, Any] = {}

    async def connect(self) -> Client:
        """Resolve the agent card once and build the A2A client."""
        if self._client is None:
            card = await A2ACardResolver(self._http, self.url).get_agent_card()
            self.card = {
                "name": card.name,
                "version": card.version,
                "description": card.description,
                "skills": [skill.id for skill in card.skills],
            }
            self._client = ClientFactory(ClientConfig(httpx_client=self._http)).create(card)
        return self._client

    async def close(self) -> None:
        """Release the HTTP client."""
        await self._http.aclose()

    async def turn(self, body: dict[str, Any]) -> AsyncIterator[str]:
        """Send one user turn (or an approval answer) and stream events."""
        try:
            client = await self.connect()
            context_id = str(body.get("context_id") or uuid.uuid4())
            task_id = str(body.get("task_id") or "")
            parts = []
            if "consent" in body:
                parts = consent_reply_parts(
                    _consents(body.get("consents", [])), granted=bool(body["consent"])
                )
            elif body.get("choices"):
                parts = choice_reply_parts(
                    {str(k): [str(i) for i in v] for k, v in body["choices"].items()}
                )
            message = user_message(
                str(body.get("text") or ""),
                context_id=context_id,
                task_id=task_id or None,
                extra_parts=parts,
            )
            async for response in client.send_message(SendMessageRequest(message=message)):
                for event in project(response):
                    payload = _event_payload(event, context_id)
                    if payload:
                        yield _sse(payload)
                    if isinstance(event, TurnEnded):
                        return
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("GUI turn failed: %s", exc)
            yield _sse({"type": "error", "text": f"{type(exc).__name__}: {exc}"})


def _consents(raw: list[dict[str, Any]]) -> list[Any]:
    from deep_agents_sdk.models import ConsentRequest  # noqa: PLC0415  # pylint: disable=C0415

    return [ConsentRequest.model_validate(item) for item in raw]


def _event_payload(event: object, context_id: str) -> dict[str, Any] | None:
    match event:
        case TaskStarted(task_id=task_id):
            return {"type": "task", "task_id": task_id, "context_id": context_id}
        case TextChunk(text=text):
            return {"type": "text", "text": text}
        case Progress(text=text):
            return {"type": "progress", "text": text}
        case StepUpdate(label=label, status=status, subagent=subagent):
            mark = {"succeeded": "✓ ", "failed": "✗ ", "refused": "⊘ "}.get(status, "")
            who = f"{subagent}: " if subagent else ""
            return {"type": "progress", "text": f"{mark}{who}{label}"}
        case ChartReceived(chart=chart):
            return {"type": "chart", "chart": chart.model_dump(mode="json", by_alias=True)}
        case TurnEnded() as end:
            return {
                "type": "end",
                "state": state_label(end.state),
                "failed": end.state in (TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED),
                "task_id": end.task_id,
                "text": end.text,
                "consents": [c.model_dump(by_alias=False) for c in end.consents],
                "choices": [c.model_dump(by_alias=False) for c in end.choices],
            }
    return None


def build_app(backend: GuiBackend) -> Starlette:
    """The page, the agent card, and the turn stream."""

    async def index(_request: Request) -> Response:
        return HTMLResponse(_PAGE.read_text(encoding="utf-8"))

    async def card(_request: Request) -> Response:
        try:
            await backend.connect()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}", "url": backend.url})
        return JSONResponse({**backend.card, "url": backend.url})

    async def turn(request: Request) -> Response:
        body = await request.json()
        return StreamingResponse(
            backend.turn(body),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await backend.close()

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/card", card),
            Route("/api/turn", turn, methods=["POST"]),
        ],
        lifespan=lifespan,
    )


def run_gui(*, url: str, host: str, port: int, open_browser: bool) -> int:
    """Serve the chat page until interrupted."""
    app = build_app(GuiBackend(url))
    address = f"http://{host}:{port}"
    print(f"Chat UI on {address}  (agent: {url})")
    if open_browser:
        webbrowser.open(address)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0

"""A2A client: call a running agent over the wire."""

from __future__ import annotations

import sys
import uuid

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState

from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_TERMINAL_STATES = frozenset(
    {
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_REJECTED,
    }
)


def _status_text(status: object) -> str:
    """Extract display text from a task status update."""
    message = getattr(status, "message", None)
    if message is None:
        return ""
    return "".join(part.text for part in message.parts if part.text)


async def call_agent(prompt: str, *, base_url: str) -> int:
    """Send *prompt* to the agent at *base_url* and print its stream."""
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as http_client:
        card = await A2ACardResolver(http_client, base_url).get_agent_card()
        print(
            f"connected: {card.name} v{card.version} | skills: {[s.id for s in card.skills]}",
            file=sys.stderr,
        )

        client = ClientFactory(ClientConfig(httpx_client=http_client)).create(card)
        request = SendMessageRequest(
            message=Message(
                message_id=str(uuid.uuid4()),
                role=Role.ROLE_USER,
                parts=[Part(text=prompt)],
            )
        )

        exit_code = 0
        async for response in client.send_message(request):
            which = response.WhichOneof("payload")
            if which == "artifact_update":
                for part in response.artifact_update.artifact.parts:
                    if part.text:
                        print(part.text, end="", flush=True)
            elif which == "status_update":
                state = response.status_update.status.state
                text = _status_text(response.status_update.status)
                if text:
                    print(f"\n  [{TaskState.Name(state)}] {text}", file=sys.stderr)
                if state == TaskState.TASK_STATE_FAILED:
                    exit_code = 1
                if state in _TERMINAL_STATES:
                    break
            elif which == "task":
                print(f"task {response.task.id}", file=sys.stderr)

        print(file=sys.stderr)
        return exit_code

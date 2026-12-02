"""A new user message must not run while an approval or choice is unanswered."""

from __future__ import annotations

import pytest
from a2a.auth.user import UnauthenticatedUser
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.types import Message, Part, Role, SendMessageRequest
from langgraph.types import Command
from pydantic import SecretStr

from deep_agents_sdk.config import AgentConfig, AppConfig, McpConfig, ModelConfig
from deep_agents_sdk.core.a2a_executor import CustomDeepAgentExecutor, _data_value, _PendingInput
from deep_agents_sdk.models import (
    CONSENT_RESPONSE_KIND,
    ChoiceOption,
    ChoiceRequest,
    ConsentRequest,
    ConsentResponse,
)


def _config() -> AppConfig:
    return AppConfig(
        name="test-agent",
        env="local",
        model=ModelConfig(api_key=SecretStr("sk-ant-test"), anthropic_model_id="claude-sonnet-5"),
        mcp=McpConfig(),
        agent=AgentConfig(),
    )


def _context(*parts: Part, context_id: str = "thread-1") -> RequestContext:
    message = Message(
        message_id="m1", role=Role.ROLE_USER, parts=list(parts), context_id=context_id
    )
    return RequestContext(
        call_context=ServerCallContext(user=UnauthenticatedUser(), state={}),
        request=SendMessageRequest(message=message),
    )


def _consent() -> ConsentRequest:
    return ConsentRequest(request_id="0", tool_name="submit_change_set")


class _Queue:
    """Collects A2A events so execute can run without a server."""

    def __init__(self) -> None:
        self.events: list[object] = []

    async def enqueue_event(self, event: object) -> None:
        self.events.append(event)


class TestUnansweredPause:
    @pytest.mark.unit
    def test_a_text_message_does_not_resume_a_pending_approval(self):
        executor = CustomDeepAgentExecutor(_config())
        executor._pending["thread-1"] = _PendingInput(consents=[_consent()])
        context = _context(Part(text="book October instead"))

        resume = executor._resume_command(context, "thread-1")

        assert resume is None
        assert executor._unanswered_pause("thread-1", resume) is not None
        assert "thread-1" in executor._pending

    @pytest.mark.unit
    def test_a_consent_response_resumes_and_is_not_blocked(self):
        executor = CustomDeepAgentExecutor(_config())
        executor._pending["thread-1"] = _PendingInput(consents=[_consent()])
        context = _context(
            Part(
                data=_data_value(
                    {
                        "kind": CONSENT_RESPONSE_KIND,
                        "data": ConsentResponse(
                            request_id="0", tool_name="submit_change_set", granted=True
                        ).model_dump(by_alias=True),
                    }
                )
            )
        )

        resume = executor._resume_command(context, "thread-1")

        assert isinstance(resume, Command)
        assert executor._unanswered_pause("thread-1", resume) is None

    @pytest.mark.unit
    def test_a_text_message_does_not_resume_a_pending_choice(self):
        executor = CustomDeepAgentExecutor(_config())
        executor._pending["thread-1"] = _PendingInput(
            choices=[
                ChoiceRequest(
                    request_id="i1",
                    question="Which account?",
                    options=[
                        ChoiceOption(id="a", label="売掛金"),
                        ChoiceOption(id="b", label="現金"),
                    ],
                )
            ]
        )
        context = _context(Part(text="just pick one"))

        resume = executor._resume_command(context, "thread-1")

        assert resume is None
        assert executor._unanswered_pause("thread-1", resume) is not None

    @pytest.mark.unit
    def test_no_pending_pause_allows_a_normal_turn(self):
        executor = CustomDeepAgentExecutor(_config())

        resume = executor._resume_command(_context(Part(text="hello")), "thread-1")

        assert resume is None
        assert executor._unanswered_pause("thread-1", resume) is None

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_execute_does_not_run_the_agent_while_approval_is_pending(self, monkeypatch):
        ran: list[str] = []

        class _Agent:
            def __init__(self, *args: object, **kwargs: object) -> None:
                ran.append("init")
                self.last_mutation_attempts: list[object] = []
                self.last_interrupts: list[object] = []

            async def run(self, *args: object, **kwargs: object):
                ran.append("run")
                if False:
                    yield None

        monkeypatch.setattr("deep_agents_sdk.core.a2a_executor.CustomDeepAgent", _Agent)
        executor = CustomDeepAgentExecutor(_config())
        executor._pending["thread-1"] = _PendingInput(consents=[_consent()])

        await executor.execute(_context(Part(text="book October instead")), _Queue())

        assert ran == []
        assert "thread-1" in executor._pending

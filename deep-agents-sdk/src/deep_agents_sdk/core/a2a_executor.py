"""Drive one agent turn and project it onto A2A events."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part, Task, TaskState, TaskStatus
from google.protobuf.json_format import ParseDict
from google.protobuf.struct_pb2 import Value
from langgraph.types import Command

from deep_agents_sdk.config import AppConfig
from deep_agents_sdk.core.consent_bridge import (
    choice_requests_from_interrupt,
    choice_responses_from_context,
    choice_resume,
    consent_requests_from_interrupt,
    consent_responses_from_context,
    decisions_payload,
)
from deep_agents_sdk.core.file_ingress import FileParseError, parse_file_references
from deep_agents_sdk.integrations.deepagents.builder import build_model
from deep_agents_sdk.integrations.file import FileFetcher
from deep_agents_sdk.integrations.mcp import MCPClientRouter, mcp_router_scope
from deep_agents_sdk.models import (
    ChoiceRequest,
    ConsentRequest,
    StreamChart,
    StreamChunk,
    StreamComplete,
    StreamError,
    StreamThought,
)
from deep_agents_sdk.models.file_processing import FileAttachment
from deep_agents_sdk.plugin import DEFAULT_PLUGIN, DomainPlugin
from deep_agents_sdk.service import CustomDeepAgent
from deep_agents_sdk.service.file_processing import FileProcessingService
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_PENDING_INPUT_REQUIRED = (
    "A previous turn is waiting for your decision. "
    "Approve, refuse, or pick an option before sending a new request."
)


@dataclass
class _PendingInput:
    """What the next inbound turn must answer before the graph can resume."""

    consents: list[ConsentRequest] = field(default_factory=list)
    choices: list[ChoiceRequest] = field(default_factory=list)


def _data_value(payload: dict[str, object]) -> Value:
    """Convert a JSON-safe mapping into the protobuf ``Value`` a DataPart holds."""
    value = Value()
    ParseDict(payload, value)
    return value


class CustomDeepAgentExecutor(AgentExecutor):
    """Runs one agent turn per inbound A2A message."""

    def __init__(self, config: AppConfig, *, plugin: DomainPlugin = DEFAULT_PLUGIN) -> None:
        """Bind configuration used to build a router and agent per request."""
        self._config = config
        self._plugin = plugin
        self._pending: dict[str, _PendingInput] = {}

    def _router(self) -> MCPClientRouter:
        """Build the MCP router from this agent's config."""
        return MCPClientRouter.from_config(self._config.mcp)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Run the turn described by *context* and stream A2A events."""
        task = context.current_task
        if task is None:
            task = Task(
                id=context.task_id or str(uuid.uuid4()),
                context_id=context.context_id or str(uuid.uuid4()),
                status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
            )
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()

        thread_id = task.context_id
        resume = self._resume_command(context, thread_id)
        if self._unanswered_pause(thread_id, resume) is not None:
            logger.warning("Rejecting new instruction while input is required: %s", thread_id)
            await updater.update_status(
                TaskState.TASK_STATE_INPUT_REQUIRED,
                updater.new_agent_message([Part(text=_PENDING_INPUT_REQUIRED)]),
            )
            return
        user_input = context.get_user_input()
        if not user_input and resume is None:
            # A resume turn can have no text; the decision is in DataParts.
            logger.warning("Rejecting turn with no user message and nothing to resume")
            await updater.failed(
                updater.new_agent_message([Part(text="No user message was supplied.")])
            )
            return

        agent = CustomDeepAgent(self._config, plugin=self._plugin)
        try:
            attachments = await self._attachments(context, resume=resume)
            failed = await self._stream_turn(
                agent,
                user_input,
                updater,
                thread_id=thread_id,
                resume=resume,
                attachments=attachments,
            )
        except FileParseError as exc:
            # Name the bad files. This is a user error, not an internal one.
            logger.warning("Rejecting turn with unparseable attachments: %s", exc.message)
            await updater.failed(updater.new_agent_message([Part(text=exc.message)]))
            return
        except Exception:  # pylint: disable=broad-exception-caught
            # Fail the task here. An exception becomes a transport error.
            logger.exception("Unhandled error during A2A turn")
            await updater.failed(
                updater.new_agent_message([Part(text="The agent failed with an internal error.")])
            )
            return

        for attempt in agent.last_mutation_attempts:
            logger.warning("Mutation refused during A2A turn: tool=%s", attempt.tool_name)

        if failed:
            return
        if await self._request_input(agent, updater, thread_id):
            return
        self._pending.pop(thread_id, None)
        await updater.complete()

    async def _attachments(
        self, context: RequestContext, *, resume: Command | None
    ) -> list[FileAttachment]:
        """Fetch and extract any files attached to this turn."""
        settings = self._config.files
        if resume is not None or not settings.enabled:
            return []
        message = context.message
        parts = list(message.parts) if message is not None else []
        references = parse_file_references(parts, settings)
        if not references:
            return []
        logger.info("Processing %d attachment(s)", len(references))
        service = FileProcessingService(
            settings=settings,
            fetcher=FileFetcher(settings),
            vision_model=build_model(self._config.model),
        )
        return await service.run(references)

    def _unanswered_pause(self, thread_id: str, resume: Command | None) -> _PendingInput | None:
        """Return the pending pause when this message does not answer it."""
        if resume is not None:
            return None
        return self._pending.get(thread_id)

    def _resume_command(self, context: RequestContext, thread_id: str) -> Command | None:
        """Build a resume command when this turn answers a pending pause."""
        pending = self._pending.get(thread_id)
        if pending is None:
            return None
        if pending.consents:
            responses = consent_responses_from_context(context)
            if not responses:
                return None
            payload = decisions_payload(pending.consents, responses)
            logger.info(
                "Resuming %s with decisions: %s",
                thread_id,
                [d["type"] for d in payload["decisions"]],
            )
            return Command(resume=payload)
        if pending.choices:
            responses = choice_responses_from_context(context)
            if not responses:
                return None
            payload = choice_resume(pending.choices, responses)
            logger.info("Resuming %s with %d choice(s)", thread_id, len(responses))
            return Command(resume=payload)
        return None

    async def _request_input(
        self, agent: CustomDeepAgent, updater: TaskUpdater, thread_id: str
    ) -> bool:
        """Surface a pause as consent or a pick-list and mark the task input-required."""
        consents: list[ConsentRequest] = []
        choices: list[ChoiceRequest] = []
        for interrupt in agent.last_interrupts:
            consents.extend(consent_requests_from_interrupt(interrupt.value))
            choices.extend(
                choice_requests_from_interrupt(interrupt.value, interrupt_id=str(interrupt.id))
            )
        if consents:
            self._pending[thread_id] = _PendingInput(consents=consents)
            parts = [Part(data=_data_value(request.to_part_data())) for request in consents]
            logger.info("Awaiting consent for %s", [request.tool_name for request in consents])
        elif choices:
            self._pending[thread_id] = _PendingInput(choices=choices)
            parts = [Part(data=_data_value(request.to_part_data())) for request in choices]
            logger.info("Awaiting choice for %s", [request.question for request in choices])
        else:
            return False

        await updater.update_status(
            TaskState.TASK_STATE_INPUT_REQUIRED,
            updater.new_agent_message(parts),
        )
        return True

    async def _stream_turn(
        self,
        agent: CustomDeepAgent,
        user_input: str,
        updater: TaskUpdater,
        *,
        thread_id: str,
        resume: Command | None,
        attachments: list[FileAttachment],
    ) -> bool:
        """Drive one turn and publish its events."""
        artifact_id = str(uuid.uuid4())
        streamed_text = False
        failed = False

        with mcp_router_scope(self._router()):
            async for event in agent.run(
                user_input, thread_id=thread_id, resume=resume, attachments=attachments
            ):
                match event:
                    case StreamThought(display_name=label, status=status) as thought:
                        # Labels only. Tool names stay off the wire. The text line
                        # is for plain clients; the data part drives a timeline.
                        await updater.update_status(
                            TaskState.TASK_STATE_WORKING,
                            updater.new_agent_message(
                                [
                                    Part(text=f"{status}: {label or thought.step}"),
                                    Part(data=_data_value(thought.to_part_data())),
                                ]
                            ),
                        )
                    case StreamChunk(text=text):
                        # The first chunk creates the artifact; later chunks append.
                        await updater.add_artifact(
                            [Part(text=text)],
                            artifact_id=artifact_id,
                            name="answer",
                            append=streamed_text,
                        )
                        streamed_text = True
                    case StreamChart(chart=chart):
                        # A chart is data the client draws. It gets its own artifact.
                        await updater.add_artifact(
                            [Part(data=_data_value(chart.to_part_data()))],
                            artifact_id=str(uuid.uuid4()),
                            name="chart",
                        )
                    case StreamComplete(usage=usage, tool_calls=tool_calls):
                        if streamed_text:
                            await updater.add_artifact(
                                [Part(text="")],
                                artifact_id=artifact_id,
                                name="answer",
                                append=True,
                                last_chunk=True,
                            )
                        logger.info(
                            "Turn complete: tool_calls=%d model_calls=%d in=%d out=%d",
                            tool_calls,
                            usage.model_calls,
                            usage.input_tokens,
                            usage.output_tokens,
                        )
                    case StreamError(message=message, error_codes=codes):
                        failed = True
                        logger.error("Turn failed: codes=%s message=%s", list(codes), message)
                        await updater.failed(updater.new_agent_message([Part(text=message)]))

        return failed

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Reject cancellation: a turn has no interruptible long-running phase yet."""
        task_id = context.task_id or (context.current_task.id if context.current_task else "")
        context_id = context.context_id or ""
        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.reject(
            updater.new_agent_message([Part(text="This agent does not support cancellation.")])
        )

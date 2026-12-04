"""A2A AgentExecutor implementation for the Campus Policy Specialist."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from a2a.helpers.proto_helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import Part, Task, TaskState, TaskStatus

from src.a2a_specialist.agent import analyze_with_policy_specialist
from src.models import RetrievedPassage

logger = logging.getLogger(__name__)


class PolicySpecialistA2AExecutor(AgentExecutor):
    """Executes incoming A2A requests using the CrewAI Policy Specialist Agent."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        task_id = context.task_id or "task-unknown"
        context_id = context.context_id or "ctx-unknown"
        if not context.current_task:
            if context.message is not None:
                initial_task = new_task_from_user_message(context.message)
            else:
                initial_task = Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                )
            await event_queue.enqueue_event(initial_task)

        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=task_id,
            context_id=context_id,
        )

        await updater.start_work()
        try:
            raw_input = context.get_user_input()
            payload = json.loads(raw_input)
            question: str = payload["question"]
            classification: dict[str, Any] = payload.get("classification", {})
            passages = [
                RetrievedPassage.model_validate(p)
                for p in payload.get("passages", [])
            ]

            assessment = await asyncio.to_thread(
                analyze_with_policy_specialist,
                question=question,
                classification=classification,
                passages=passages,
                llm=self.llm,
            )
            assessment.a2a_task_id = task_id
            assessment.a2a_context_id = context_id
            result_json = assessment.model_dump_json(indent=2)

            await updater.add_artifact(
                parts=[Part(text=result_json, media_type="application/json")],
                name="policy_specialist_assessment.json",
            )
            msg = updater.new_agent_message(
                parts=[Part(text=result_json, media_type="application/json")]
            )
            await updater.complete(message=msg)
        except Exception as exc:
            logger.exception("PolicySpecialistA2AExecutor failed")
            err_msg = updater.new_agent_message(
                parts=[Part(text=json.dumps({"error": str(exc)}))]
            )
            await updater.failed(message=err_msg)

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "task-unknown",
            context_id=context.context_id or "ctx-unknown",
        )
        await updater.cancel()

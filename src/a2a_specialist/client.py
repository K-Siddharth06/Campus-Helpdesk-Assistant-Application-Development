"""A2A Protocol client for consulting the Policy Specialist in a separate process."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import httpx
from google.protobuf.json_format import MessageToDict

from a2a.client.card_resolver import A2ACardResolver
from a2a.client.client import ClientCallContext, ClientConfig
from a2a.client.client_factory import create_client
from a2a.types.a2a_pb2 import Message, Part, Role, SendMessageRequest

from src.config import Settings, get_settings
from src.models import RetrievedPassage, SpecialistAssessment


async def consult_policy_specialist_a2a_async(
    question: str,
    classification: dict[str, Any],
    passages: list[RetrievedPassage],
    settings: Settings | None = None,
    base_url_override: str | None = None,
) -> SpecialistAssessment:
    """Discover the remote AgentCard and send an A2A message/send request."""
    cfg = settings or get_settings()
    base_url = (base_url_override or cfg.a2a_specialist_url).rstrip("/")

    payload = {
        "question": question,
        "classification": classification,
        "passages": [p.model_dump() for p in passages],
    }
    serialized_payload = json.dumps(payload)

    async with httpx.AsyncClient(timeout=180.0) as http_client:
        resolver = A2ACardResolver(http_client, base_url)
        agent_card = await resolver.get_agent_card()

        client = await create_client(
            agent_card,
            client_config=ClientConfig(
                streaming=False,
                httpx_client=http_client,
            ),
        )
        try:
            outbound_msg = Message(
                role=Role.ROLE_USER,
                message_id=f"msg-{uuid4().hex[:10]}",
                parts=[Part(text=serialized_payload, media_type="application/json")],
            )
            request = SendMessageRequest(message=outbound_msg)
            call_ctx = ClientCallContext(timeout=180.0)

            events: list[dict[str, Any]] = []
            extracted_json_text = ""
            task_id = ""
            context_id = ""

            async for stream_resp in client.send_message(request, context=call_ctx):
                resp_dict = MessageToDict(stream_resp, preserving_proto_field_name=True)
                events.append(resp_dict)

                if stream_resp.HasField("task"):
                    task_obj = stream_resp.task
                    task_id = task_obj.id or task_id
                    context_id = task_obj.context_id or context_id
                    for artifact in task_obj.artifacts:
                        for part in artifact.parts:
                            if part.text:
                                extracted_json_text = part.text
                    if not extracted_json_text and task_obj.status.HasField("message"):
                        for part in task_obj.status.message.parts:
                            if part.text:
                                extracted_json_text = part.text
                elif stream_resp.HasField("artifact_update"):
                    upd = stream_resp.artifact_update
                    task_id = upd.task_id or task_id
                    context_id = upd.context_id or context_id
                    for part in upd.artifact.parts:
                        if part.text:
                            extracted_json_text = part.text
                elif stream_resp.HasField("status_update"):
                    upd = stream_resp.status_update
                    task_id = upd.task_id or task_id
                    context_id = upd.context_id or context_id
                    if upd.status.HasField("message"):
                        for part in upd.status.message.parts:
                            if part.text:
                                extracted_json_text = part.text
                elif stream_resp.HasField("message"):
                    for part in stream_resp.message.parts:
                        if part.text:
                            extracted_json_text = part.text
        finally:
            await client.close()

    if not extracted_json_text:
        raise RuntimeError(
            f"A2A Policy Specialist returned empty response. Events: {json.dumps(events)}"
        )

    parsed_data = json.loads(extracted_json_text)
    if "error" in parsed_data and "summary" not in parsed_data:
        raise RuntimeError(f"A2A Policy Specialist error: {parsed_data['error']}")

    assessment = SpecialistAssessment.model_validate(parsed_data)
    if task_id:
        assessment.a2a_task_id = task_id
    if context_id:
        assessment.a2a_context_id = context_id

    assessment.raw_a2a_exchange = {
        "protocol": "A2A (JSON-RPC)",
        "specialist_url": base_url,
        "agent_card": {
            "name": agent_card.name,
            "version": agent_card.version,
            "skills": [s.id for s in agent_card.skills],
            "interfaces": [i.url for i in agent_card.supported_interfaces],
        },
        "request": {
            "message_id": outbound_msg.message_id,
            "question": question,
            "passages_sent": len(passages),
        },
        "response": {
            "task_id": assessment.a2a_task_id,
            "context_id": assessment.a2a_context_id,
            "events_count": len(events),
            "events": events,
        },
    }
    return assessment


def consult_policy_specialist_a2a(
    question: str,
    classification: dict[str, Any],
    passages: list[RetrievedPassage],
    settings: Settings | None = None,
    base_url_override: str | None = None,
) -> SpecialistAssessment:
    """Synchronous wrapper for invoking the A2A Policy Specialist from LangGraph nodes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            consult_policy_specialist_a2a_async(
                question=question,
                classification=classification,
                passages=passages,
                settings=settings,
                base_url_override=base_url_override,
            )
        )

    # If called from inside an active event loop (e.g. FastAPI async route), run in worker thread
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            asyncio.run,
            consult_policy_specialist_a2a_async(
                question=question,
                classification=classification,
                passages=passages,
                settings=settings,
                base_url_override=base_url_override,
            ),
        )
        return future.result()

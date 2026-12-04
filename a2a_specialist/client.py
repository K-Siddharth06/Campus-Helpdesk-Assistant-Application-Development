"""A2A client (consult_policy_specialist) with JSONL & SQLite logging and resilient fallback."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from google.protobuf.json_format import MessageToDict

from a2a.client.card_resolver import A2ACardResolver
from a2a.client.client import ClientCallContext, ClientConfig
from a2a.client.client_factory import create_client
from a2a.types.a2a_pb2 import Message, Part, Role, SendMessageRequest

from config import Settings, get_settings
from models import RetrievedChunk, SpecialistFindings, utc_now_iso


def _append_a2a_jsonl(log_path: Path, entry: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


async def _consult_async(
    question: str,
    category: str,
    chunks: list[RetrievedChunk],
    draft_answer: str,
    base_url: str,
) -> SpecialistFindings:
    payload = {
        "question": question,
        "category": category,
        "draft_answer": draft_answer,
        "chunks": [c.model_dump() for c in chunks],
    }
    serialized = json.dumps(payload)

    async with httpx.AsyncClient(timeout=180.0) as http_client:
        resolver = A2ACardResolver(http_client, base_url)
        agent_card = await resolver.get_agent_card()
        client = await create_client(
            agent_card,
            client_config=ClientConfig(streaming=False, httpx_client=http_client),
        )
        try:
            outbound_msg = Message(
                role=Role.ROLE_USER,
                message_id=f"msg-{uuid4().hex[:10]}",
                parts=[Part(text=serialized, media_type="application/json")],
            )
            request = SendMessageRequest(message=outbound_msg)
            call_ctx = ClientCallContext(timeout=180.0)

            events: list[dict[str, Any]] = []
            extracted_json = ""
            task_id = ""
            context_id = ""

            async for stream_resp in client.send_message(request, context=call_ctx):
                events.append(MessageToDict(stream_resp, preserving_proto_field_name=True))
                if stream_resp.HasField("task"):
                    t = stream_resp.task
                    task_id = t.id or task_id
                    context_id = t.context_id or context_id
                    for art in t.artifacts:
                        for p in art.parts:
                            if p.text:
                                extracted_json = p.text
                    if not extracted_json and t.status.HasField("message"):
                        for p in t.status.message.parts:
                            if p.text:
                                extracted_json = p.text
                elif stream_resp.HasField("artifact_update"):
                    upd = stream_resp.artifact_update
                    task_id = upd.task_id or task_id
                    context_id = upd.context_id or context_id
                    for p in upd.artifact.parts:
                        if p.text:
                            extracted_json = p.text
                elif stream_resp.HasField("status_update"):
                    upd = stream_resp.status_update
                    task_id = upd.task_id or task_id
                    context_id = upd.context_id or context_id
                    if upd.status.HasField("message"):
                        for p in upd.status.message.parts:
                            if p.text:
                                extracted_json = p.text
                elif stream_resp.HasField("message"):
                    for p in stream_resp.message.parts:
                        if p.text:
                            extracted_json = p.text
        finally:
            await client.close()

    if not extracted_json:
        raise RuntimeError(f"Empty A2A response. Events={events}")

    data = json.loads(extracted_json)
    if "error" in data and "summary" not in data:
        raise RuntimeError(f"A2A specialist error: {data['error']}")

    findings = SpecialistFindings.model_validate(data)
    if task_id:
        findings.a2a_task_id = task_id
    if context_id:
        findings.a2a_context_id = context_id
    findings.raw_exchange = {
        "protocol": "A2A (JSON-RPC)",
        "specialist_url": base_url,
        "agent_card": {
            "name": agent_card.name,
            "version": agent_card.version,
            "skills": [s.id for s in agent_card.skills],
        },
        "request": {
            "message_id": outbound_msg.message_id,
            "category": category,
            "chunks_sent": len(chunks),
        },
        "response": {
            "task_id": findings.a2a_task_id,
            "context_id": findings.a2a_context_id,
            "events_count": len(events),
            "events": events,
        },
    }
    return findings


def consult_policy_specialist(
    enquiry_id: str,
    question: str,
    category: str,
    chunks: list[RetrievedChunk],
    draft_answer: str = "",
    settings: Settings | None = None,
    base_url_override: str | None = None,
) -> tuple[SpecialistFindings, int]:
    """Call separate-process A2A Policy Specialist; escalate gracefully on network/timeout error."""
    cfg = settings or get_settings()
    base_url = (base_url_override or cfg.a2a_specialist_url).rstrip("/")
    log_path = cfg.resolve_path(cfg.a2a_log_path)
    t0 = time.perf_counter()

    try:
        try:
            asyncio.get_running_loop()
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                findings = pool.submit(
                    asyncio.run,
                    _consult_async(question, category, chunks, draft_answer, base_url),
                ).result()
        except RuntimeError:
            findings = asyncio.run(
                _consult_async(question, category, chunks, draft_answer, base_url)
            )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        _append_a2a_jsonl(
            log_path,
            {
                "timestamp": utc_now_iso(),
                "enquiry_id": enquiry_id,
                "specialist_url": base_url,
                "status": findings.a2a_status,
                "task_id": findings.a2a_task_id,
                "duration_ms": elapsed_ms,
                "conflicts_detected": findings.conflicts_detected,
                "raw_exchange": findings.raw_exchange,
            },
        )
        return findings, elapsed_ms
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        err_findings = SpecialistFindings(
            a2a_status="ERROR",
            summary=f"A2A Policy Specialist service error: {exc}",
            requires_escalation=True,
            escalation_reasons=[f"A2A specialist unreachable or timed out ({exc})"],
            confidence=0.0,
            citations=[c.citation for c in chunks],
            raw_exchange={"protocol": "A2A (JSON-RPC)", "specialist_url": base_url, "error": str(exc)},
        )
        _append_a2a_jsonl(
            log_path,
            {
                "timestamp": utc_now_iso(),
                "enquiry_id": enquiry_id,
                "specialist_url": base_url,
                "status": "ERROR",
                "duration_ms": elapsed_ms,
                "error": str(exc),
            },
        )
        return err_findings, elapsed_ms

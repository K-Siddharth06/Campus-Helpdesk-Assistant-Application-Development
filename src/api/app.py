"""FastAPI backend for Campus Helpdesk Assistant (LangGraph + CrewAI + A2A + n8n)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.models import EnquiryRequest, HumanDecisionRequest, TicketRecord, utc_now_iso
from src.rag.indexer import index_documents
from src.workflow.graph import HelpdeskOrchestrator


class OutcomeLogRequest(BaseModel):
    ticket_id: str
    enquiry_id: str = ""
    status: str
    channel: str = "n8n"
    email_to: str = ""
    email_subject: str = ""
    n8n_execution_id: str = ""
    notes: str = ""
    raw_payload: dict[str, Any] = Field(default_factory=dict)


def create_api_app(
    settings: Settings | None = None,
    orchestrator: HelpdeskOrchestrator | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    orch = orchestrator or HelpdeskOrchestrator(settings=cfg)

    app = FastAPI(
        title="Campus Helpdesk Assistant API",
        description="LangGraph + CrewAI + RAG + A2A Policy Specialist + HITL + n8n",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        a2a_status = "unreachable"
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{cfg.a2a_specialist_url.rstrip('/')}/health")
                if r.status_code == 200:
                    a2a_status = "ok"
        except Exception:
            a2a_status = "unreachable"
        return {
            "status": "ok",
            "service": "campus-helpdesk-api",
            "a2a_specialist_status": a2a_status,
            "a2a_specialist_url": cfg.a2a_specialist_url,
        }

    @app.post("/api/v1/enquiries", response_model=TicketRecord)
    def submit_enquiry(req: EnquiryRequest) -> TicketRecord:
        try:
            return orch.submit_enquiry(req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/v1/tickets", response_model=list[TicketRecord])
    def list_tickets(status: str | None = None) -> list[TicketRecord]:
        return orch.store.list_tickets(status=status)

    @app.get("/api/v1/tickets/{ticket_id}", response_model=TicketRecord)
    def get_ticket(ticket_id: str) -> TicketRecord:
        ticket = orch.store.get_ticket(ticket_id)
        if ticket is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
        return ticket

    @app.post("/api/v1/tickets/{ticket_id}/decision", response_model=TicketRecord)
    def decide_ticket(ticket_id: str, req: HumanDecisionRequest) -> TicketRecord:
        try:
            return orch.submit_human_decision(ticket_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/audit-logs")
    def audit_logs(ticket_id: str | None = None) -> list[dict[str, Any]]:
        return orch.store.get_audit_logs(ticket_id=ticket_id)

    @app.post("/api/v1/outcomes/log")
    def record_outcome(req: OutcomeLogRequest) -> dict[str, Any]:
        log_dir = cfg.resolve_path(cfg.n8n_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "outcomes.jsonl"
        entry = {
            "recorded_at": utc_now_iso(),
            **req.model_dump(),
        }
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        orch.store.append_audit(req.ticket_id, "N8N_OUTCOME_RECORDED", entry)
        return {"recorded": True, "log_file": str(log_file), "entry": entry}

    @app.post("/api/v1/rag/reindex")
    def reindex_documents() -> dict[str, Any]:
        count = index_documents(settings=cfg, force_rebuild=True)
        return {"reindexed_chunks": count}

    return app


app = create_api_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "src.api.app:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )

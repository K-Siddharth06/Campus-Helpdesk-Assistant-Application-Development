"""LangGraph StateGraph orchestrating Enquiry, RAG, A2A Specialist, Review, and HITL."""

from __future__ import annotations

import logging
from typing import Any, Callable, TypedDict
from uuid import uuid4

import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.a2a_specialist.client import consult_policy_specialist_a2a
from src.agents.crew_agents import run_enquiry_intake, run_response_review_crew
from src.config import Settings, get_settings
from src.models import (
    EnquiryClassification,
    EnquiryRequest,
    HumanDecisionRequest,
    RetrievedPassage,
    ReviewedResponse,
    SpecialistAssessment,
    TicketRecord,
)
from src.rag.retriever import CampusPolicyRetriever
from src.storage.ticket_store import SQLiteTicketStore

logger = logging.getLogger(__name__)


class HelpdeskState(TypedDict, total=False):
    ticket_id: str
    enquiry: dict[str, Any]
    classification: dict[str, Any]
    retrieved_passages: list[dict[str, Any]]
    citations: list[str]
    specialist_assessment: dict[str, Any]
    a2a_exchange: dict[str, Any]
    conflicts: list[dict[str, Any]]
    missing_evidence: bool
    requires_human_approval: bool
    escalation_reasons: list[str]
    draft_response: str
    reviewer_notes: str
    human_decision: str | None
    human_reviewer: str | None
    human_decision_notes: str | None
    final_response: str
    status: str
    execution_trace: list[str]


def build_helpdesk_graph(
    *,
    intake_fn: Callable[..., EnquiryClassification] = run_enquiry_intake,
    retriever_factory: Callable[[], Any] | None = None,
    specialist_fn: Callable[..., SpecialistAssessment] = consult_policy_specialist_a2a,
    review_fn: Callable[..., ReviewedResponse] = run_response_review_crew,
    settings: Settings | None = None,
    checkpointer: Any | None = None,
):
    """Build and compile the LangGraph StateGraph for campus helpdesk workflows."""
    cfg = settings or get_settings()
    cached_retriever: Any | None = None

    def _get_retriever() -> Any:
        nonlocal cached_retriever
        if retriever_factory is not None:
            return retriever_factory()
        if cached_retriever is None:
            cached_retriever = CampusPolicyRetriever(settings=cfg)
        return cached_retriever

    def enquiry_intake_node(state: HelpdeskState) -> HelpdeskState:
        enquiry = state["enquiry"]
        classification = intake_fn(
            question=enquiry["question"],
            student_program=enquiry.get("student_program", "General"),
        )
        trace = list(state.get("execution_trace", []))
        trace.append(f"enquiry_intake(category={classification.category})")
        return {
            "classification": classification.model_dump(),
            "execution_trace": trace,
        }

    def rag_retrieval_node(state: HelpdeskState) -> HelpdeskState:
        classification = state["classification"]
        queries = classification.get("search_queries") or [state["enquiry"]["question"]]
        retriever = _get_retriever()
        passages: list[RetrievedPassage] = retriever.retrieve(queries)
        citations = list(dict.fromkeys(p.citation for p in passages))
        trace = list(state.get("execution_trace", []))
        trace.append(f"rag_retrieval(passages={len(passages)})")
        return {
            "retrieved_passages": [p.model_dump() for p in passages],
            "citations": citations,
            "execution_trace": trace,
        }

    def a2a_specialist_node(state: HelpdeskState) -> HelpdeskState:
        enquiry = state["enquiry"]
        classification = state["classification"]
        passages = [
            RetrievedPassage.model_validate(p)
            for p in state.get("retrieved_passages", [])
        ]
        assessment = specialist_fn(
            question=enquiry["question"],
            classification=classification,
            passages=passages,
            settings=cfg,
        )
        trace = list(state.get("execution_trace", []))
        trace.append(
            f"a2a_policy_specialist(task_id={assessment.a2a_task_id or 'local'}, "
            f"conflicts={len(assessment.conflicts)}, "
            f"missing_evidence={assessment.missing_evidence})"
        )
        return {
            "specialist_assessment": assessment.model_dump(exclude={"raw_a2a_exchange"}),
            "a2a_exchange": assessment.raw_a2a_exchange,
            "conflicts": [c.model_dump() for c in assessment.conflicts],
            "missing_evidence": assessment.missing_evidence,
            "requires_human_approval": assessment.requires_human_approval,
            "escalation_reasons": list(assessment.escalation_reasons),
            "execution_trace": trace,
        }

    def response_review_node(state: HelpdeskState) -> HelpdeskState:
        enquiry = state["enquiry"]
        classification = EnquiryClassification.model_validate(state["classification"])
        passages = [
            RetrievedPassage.model_validate(p)
            for p in state.get("retrieved_passages", [])
        ]
        specialist_dict = dict(state.get("specialist_assessment", {}))
        specialist_dict["raw_a2a_exchange"] = state.get("a2a_exchange", {})
        specialist = SpecialistAssessment.model_validate(specialist_dict)

        reviewed = review_fn(
            question=enquiry["question"],
            requester_name=enquiry["requester_name"],
            classification=classification,
            passages=passages,
            specialist=specialist,
        )
        requires_human = (
            reviewed.recommend_human_approval
            or bool(state.get("requires_human_approval", False))
            or cfg.approval_mode.lower().strip() == "always"
        )
        escalation_reasons = list(dict.fromkeys(
            list(state.get("escalation_reasons", [])) + list(reviewed.escalation_reasons)
        ))
        if cfg.approval_mode.lower().strip() == "always" and not escalation_reasons:
            escalation_reasons.append("Global APPROVAL_MODE=always policy")

        trace = list(state.get("execution_trace", []))
        trace.append(f"response_review(requires_human={requires_human})")
        return {
            "draft_response": reviewed.draft_response,
            "citations": reviewed.citations_used or state.get("citations", []),
            "reviewer_notes": reviewed.reviewer_notes,
            "requires_human_approval": requires_human,
            "escalation_reasons": escalation_reasons,
            "status": "PENDING_HUMAN_APPROVAL" if requires_human else "APPROVED_AUTO",
            "execution_trace": trace,
        }

    def route_after_review(state: HelpdeskState) -> str:
        if state.get("requires_human_approval"):
            return "human_approval"
        return "auto_approve"

    def human_approval_node(state: HelpdeskState) -> HelpdeskState:
        decision_payload = interrupt(
            {
                "ticket_id": state["ticket_id"],
                "question": state["enquiry"]["question"],
                "draft_response": state.get("draft_response", ""),
                "conflicts": state.get("conflicts", []),
                "missing_evidence": state.get("missing_evidence", False),
                "escalation_reasons": state.get("escalation_reasons", []),
                "citations": state.get("citations", []),
            }
        )
        decision = str(decision_payload.get("decision", "reject")).lower()
        reviewer_name = str(decision_payload.get("reviewer_name", "Staff Reviewer"))
        reviewer_notes = str(decision_payload.get("reviewer_notes", ""))
        edited = decision_payload.get("edited_response")

        trace = list(state.get("execution_trace", []))
        trace.append(f"human_approval(decision={decision}, reviewer={reviewer_name})")

        if decision == "approve":
            final_text = edited.strip() if isinstance(edited, str) and edited.strip() else state.get("draft_response", "")
            return {
                "human_decision": "approve",
                "human_reviewer": reviewer_name,
                "human_decision_notes": reviewer_notes,
                "final_response": final_text,
                "status": "APPROVED_BY_STAFF",
                "execution_trace": trace,
            }

        return {
            "human_decision": "reject",
            "human_reviewer": reviewer_name,
            "human_decision_notes": reviewer_notes,
            "final_response": "",
            "status": "REJECTED_BY_STAFF",
            "execution_trace": trace,
        }

    def auto_approve_node(state: HelpdeskState) -> HelpdeskState:
        trace = list(state.get("execution_trace", []))
        trace.append("auto_approve")
        return {
            "human_decision": "auto_approved",
            "human_reviewer": "Automated Policy Gate",
            "human_decision_notes": "No conflicts, sufficient evidence, routine enquiry.",
            "final_response": state.get("draft_response", ""),
            "status": "APPROVED_AUTO",
            "execution_trace": trace,
        }

    builder = StateGraph(HelpdeskState)
    builder.add_node("enquiry_intake", enquiry_intake_node)
    builder.add_node("rag_retrieval", rag_retrieval_node)
    builder.add_node("a2a_policy_specialist", a2a_specialist_node)
    builder.add_node("response_review", response_review_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("auto_approve", auto_approve_node)

    builder.add_edge(START, "enquiry_intake")
    builder.add_edge("enquiry_intake", "rag_retrieval")
    builder.add_edge("rag_retrieval", "a2a_policy_specialist")
    builder.add_edge("a2a_policy_specialist", "response_review")
    builder.add_conditional_edges(
        "response_review",
        route_after_review,
        {
            "human_approval": "human_approval",
            "auto_approve": "auto_approve",
        },
    )
    builder.add_edge("human_approval", END)
    builder.add_edge("auto_approve", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


class HelpdeskOrchestrator:
    """High-level coordinator tying LangGraph, SQLite ticket store, and n8n callbacks."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: SQLiteTicketStore | None = None,
        graph: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or SQLiteTicketStore(
            self.settings.resolve_path(self.settings.sqlite_db_path)
        )
        self.graph = graph or build_helpdesk_graph(settings=self.settings)

    def _state_to_ticket(
        self,
        ticket_id: str,
        req: EnquiryRequest,
        state: dict[str, Any],
    ) -> TicketRecord:
        is_interrupted = "__interrupt__" in state
        status = state.get("status", "PENDING_HUMAN_APPROVAL" if is_interrupted else "PROCESSING")
        if is_interrupted:
            status = "PENDING_HUMAN_APPROVAL"

        return TicketRecord(
            ticket_id=ticket_id,
            enquiry_id=req.enquiry_id,
            requester_name=req.requester_name,
            requester_email=req.requester_email,
            question=req.question,
            student_program=req.student_program,
            source_channel=req.source_channel,
            status=status,
            category=state.get("classification", {}).get("category", ""),
            classification=state.get("classification", {}),
            retrieved_passages=state.get("retrieved_passages", []),
            citations=state.get("citations", []),
            specialist_assessment=state.get("specialist_assessment", {}),
            a2a_exchange=state.get("a2a_exchange", {}),
            conflicts=state.get("conflicts", []),
            missing_evidence=bool(state.get("missing_evidence", False)),
            requires_human_approval=bool(state.get("requires_human_approval", is_interrupted)),
            escalation_reasons=state.get("escalation_reasons", []),
            draft_response=state.get("draft_response", ""),
            final_response=state.get("final_response", ""),
            reviewer_notes=state.get("reviewer_notes", ""),
            human_decision=state.get("human_decision"),
            human_reviewer=state.get("human_reviewer"),
            human_decision_notes=state.get("human_decision_notes"),
            resume_url=req.resume_url,
            email_subject=f"[Campus Helpdesk #{ticket_id}] Response to Your Enquiry",
        )

    def submit_enquiry(self, req: EnquiryRequest) -> TicketRecord:
        ticket_id = f"TKT-{uuid4().hex[:8].upper()}"
        config = {"configurable": {"thread_id": ticket_id}}
        initial_state: HelpdeskState = {
            "ticket_id": ticket_id,
            "enquiry": req.model_dump(),
            "execution_trace": [],
        }

        result_state = self.graph.invoke(initial_state, config=config)
        record = self._state_to_ticket(ticket_id, req, result_state)
        self.store.upsert_ticket(record)
        self.store.append_audit(
            ticket_id,
            "WORKFLOW_EXECUTED",
            {
                "status": record.status,
                "execution_trace": result_state.get("execution_trace", []),
                "conflicts_count": len(record.conflicts),
                "missing_evidence": record.missing_evidence,
                "citations": record.citations,
            },
        )
        return record

    def submit_human_decision(
        self,
        ticket_id: str,
        decision_req: HumanDecisionRequest,
    ) -> TicketRecord:
        existing = self.store.get_ticket(ticket_id)
        if existing is None:
            raise KeyError(f"Ticket {ticket_id} not found")
        if existing.status != "PENDING_HUMAN_APPROVAL":
            raise ValueError(
                f"Ticket {ticket_id} is in status {existing.status}, not PENDING_HUMAN_APPROVAL"
            )

        config = {"configurable": {"thread_id": ticket_id}}
        snapshot = self.graph.get_state(config)
        if snapshot and getattr(snapshot, "next", None):
            resumed_state = self.graph.invoke(
                Command(resume=decision_req.model_dump()),
                config=config,
            )
            existing.status = resumed_state["status"]
            existing.human_decision = resumed_state.get("human_decision")
            existing.human_reviewer = resumed_state.get("human_reviewer")
            existing.human_decision_notes = resumed_state.get("human_decision_notes")
            existing.final_response = resumed_state.get("final_response", "")
        else:
            # Fallback if process restarted after initial SQLite persistence
            if decision_req.decision == "approve":
                existing.status = "APPROVED_BY_STAFF"
                existing.human_decision = "approve"
                existing.final_response = (
                    decision_req.edited_response.strip()
                    if decision_req.edited_response and decision_req.edited_response.strip()
                    else existing.draft_response
                )
            else:
                existing.status = "REJECTED_BY_STAFF"
                existing.human_decision = "reject"
                existing.final_response = ""
            existing.human_reviewer = decision_req.reviewer_name
            existing.human_decision_notes = decision_req.reviewer_notes

        callback_status = self._notify_n8n(existing)
        existing.n8n_callback_status = callback_status
        self.store.upsert_ticket(existing)
        self.store.append_audit(
            ticket_id,
            "HUMAN_DECISION_SUBMITTED",
            {
                "decision": existing.human_decision,
                "reviewer": existing.human_reviewer,
                "notes": existing.human_decision_notes,
                "status": existing.status,
                "n8n_callback_status": callback_status,
            },
        )
        return existing

    def _notify_n8n(self, ticket: TicketRecord) -> str:
        """Resume an awaiting n8n Wait node or trigger the n8n approval webhook."""
        target_url = ticket.resume_url or self.settings.n8n_approval_webhook_url
        if not target_url:
            return "skipped:no_url"

        payload = {
            "ticket_id": ticket.ticket_id,
            "enquiry_id": ticket.enquiry_id,
            "requester_name": ticket.requester_name,
            "requester_email": ticket.requester_email,
            "from_email": self.settings.smtp_user,
            "question": ticket.question,
            "status": ticket.status,
            "decision": ticket.human_decision,
            "human_reviewer": ticket.human_reviewer,
            "human_decision_notes": ticket.human_decision_notes,
            "final_response": ticket.final_response,
            "citations": ticket.citations,
            "conflicts": ticket.conflicts,
            "email_subject": ticket.email_subject,
        }
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(target_url, json=payload)
                return f"http_{resp.status_code}"
        except Exception as exc:
            logger.warning("Failed to notify n8n at %s: %s", target_url, exc)
            return f"error:{exc}"

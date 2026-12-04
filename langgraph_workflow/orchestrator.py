"""11-step CAMPUSOS LangGraph StateGraph with SqliteSaver checkpoints and HITL."""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from a2a_specialist.client import consult_policy_specialist
from agents.crew import (
    classify_enquiry_intent,
    revalidate_edited_response,
    run_enquiry_analyst,
    run_response_quality_reviewer,
)
from config import Settings, get_settings
from integrations.n8n_email import trigger_n8n_and_deliver
from langgraph_workflow.state import CampusWorkflowState
from models import (
    EnquirySubmission,
    HumanReviewDecision,
    RetrievedChunk,
    SpecialistFindings,
    utc_now_iso,
)
from rag.pipeline import CampusRAGPipeline
from storage.db import CampusDB


def build_campus_graph(
    *,
    db: CampusDB,
    rag_pipeline: CampusRAGPipeline,
    settings: Settings | None = None,
    checkpointer: Any | None = None,
    classify_fn: Callable[[str], tuple[str, list[str]]] = classify_enquiry_intent,
    analyst_fn: Callable[..., Any] = run_enquiry_analyst,
    specialist_fn: Callable[..., tuple[SpecialistFindings, int]] = consult_policy_specialist,
    reviewer_fn: Callable[..., Any] = run_response_quality_reviewer,
    revalidate_fn: Callable[..., Any] = revalidate_edited_response,
    deliver_fn: Callable[..., dict[str, Any]] = trigger_n8n_and_deliver,
):
    cfg = settings or get_settings()

    def _emit(state: CampusWorkflowState, msg: str) -> list[str]:
        ev = list(state.get("execution_events", []))
        ev.append(f"[{utc_now_iso()}] {msg}")
        return ev

    # Step 01: Receive Enquiry
    def receive_enquiry(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        db.upsert_enquiry({**state, "status": "PROCESSING"})
        db.log_audit(eid, "ENQUIRY_RECEIVED", state.get("source_channel", "streamlit"), {"question": state["question"]})
        db.record_replay_step(
            eid, "01", "receive_enquiry", "DONE",
            f"Assigned {eid} for {state.get('requester_name')}",
            {"requester_email": state.get("requester_email"), "program": state.get("student_program")},
        )
        return {"status": "PROCESSING", "execution_events": _emit(state, "01 receive_enquiry")}

    # Step 02: Classify Intent
    def classify_enquiry(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        category, keywords = classify_fn(state["question"])
        db.record_replay_step(
            eid, "02", "classify_enquiry", "DONE",
            f"Category={category} ({len(keywords)} keywords)",
            {"category": category, "keywords": keywords},
        )
        next_state = {**state, "category": category, "keywords": keywords}
        db.upsert_enquiry(next_state)
        return {
            "category": category,
            "keywords": keywords,
            "execution_events": _emit(state, f"02 classify_enquiry -> {category}"),
        }

    # Step 03: Retrieve Evidence
    def retrieve_evidence(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        extra = [" ".join(state.get("keywords", [])[:6])] if state.get("keywords") else []
        chunks, metrics = rag_pipeline.retrieve(state["question"], extra_queries=extra)
        citations = list(dict.fromkeys(c.citation for c in chunks))
        chunk_dicts = [c.model_dump() for c in chunks]
        sufficient = bool(metrics["evidence_sufficient"])

        if not sufficient:
            db.add_unanswered(
                eid,
                state["question"],
                metrics["insufficiency_reason"],
                metrics["max_similarity"],
                metrics["keyword_coverage"],
            )
            db.log_audit(eid, "LOGGED_UNANSWERED_VAULT", "retrieve_evidence", metrics)

        db.record_replay_step(
            eid, "03", "retrieve_evidence", "DONE" if sufficient else "WARNING",
            f"Retrieved {len(chunks)} chunks | max_sim={metrics['max_similarity']} | kw_cov={metrics['keyword_coverage']}",
            metrics,
        )
        updates = {
            "retrieved_chunks": chunk_dicts,
            "citations": citations,
            "max_similarity": metrics["max_similarity"],
            "keyword_coverage": metrics["keyword_coverage"],
            "evidence_sufficient": sufficient,
            "insufficiency_reason": metrics["insufficiency_reason"],
            "execution_events": _emit(state, f"03 retrieve_evidence -> sufficient={sufficient}"),
        }
        db.upsert_enquiry({**state, **updates})
        return updates

    # Step 04: CrewAI Enquiry Agent
    def invoke_enquiry_agent(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("retrieved_chunks", [])]
        rev_instr = state.get("revision_instructions", "")
        analysis, duration_ms = analyst_fn(
            question=state["question"],
            requester_name=state.get("requester_name", "Student"),
            category=state.get("category", "Academic & Administrative"),
            chunks=chunks,
            evidence_sufficient=bool(state.get("evidence_sufficient", False)),
            insufficiency_reason=state.get("insufficiency_reason", ""),
            revision_instructions=rev_instr,
        )
        db.record_flight(
            eid,
            "Student Enquiry Analyst (CrewAI Agent 1)",
            f"invoke_enquiry_agent (rev={state.get('revision_count', 0)})",
            duration_ms,
            {"question": state["question"], "chunks_count": len(chunks), "revision_instructions": rev_instr},
            analysis.model_dump(),
        )
        db.record_replay_step(
            eid, "04", "invoke_enquiry_agent", "DONE",
            f"Drafted response ({len(analysis.citations)} citations, conf={analysis.confidence:.2f})",
            {"citations": analysis.citations, "handoff_notes": analysis.specialist_handoff_notes},
        )
        updates = {
            "draft_answer": analysis.draft_answer,
            "citations": analysis.citations or state.get("citations", []),
            "key_points": analysis.key_points,
            "specialist_handoff_notes": analysis.specialist_handoff_notes,
            "analyst_confidence": analysis.confidence,
            "execution_events": _emit(state, f"04 invoke_enquiry_agent ({duration_ms}ms)"),
        }
        db.upsert_enquiry({**state, **updates})
        return updates

    # Steps 05-06: Cross-Process A2A Policy Specialist
    def contact_a2a_specialist(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        if not state.get("evidence_sufficient", False):
            skipped = SpecialistFindings(
                a2a_status="SKIPPED_NO_EVIDENCE",
                summary="Skipped A2A call because RAG evidence sufficiency gate failed.",
                missing_evidence=True,
                missing_evidence_reason=state.get("insufficiency_reason", ""),
                requires_escalation=True,
                escalation_reasons=["Insufficient documentary evidence"],
                confidence=0.1,
            )
            db.record_replay_step(
                eid, "05-06", "contact_a2a_specialist", "SKIPPED",
                "Skipped A2A specialist due to insufficient evidence; escalated.",
                skipped.model_dump(exclude={"raw_exchange"}),
            )
            return {
                "specialist_findings": skipped.model_dump(),
                "a2a_status": "SKIPPED_NO_EVIDENCE",
                "conflicts_detected": False,
                "conflict_clauses": [],
                "execution_events": _emit(state, "05-06 contact_a2a_specialist -> SKIPPED_NO_EVIDENCE"),
            }

        chunks = [RetrievedChunk.model_validate(c) for c in state.get("retrieved_chunks", [])]
        findings, duration_ms = specialist_fn(
            enquiry_id=eid,
            question=state["question"],
            category=state.get("category", "Academic & Administrative"),
            chunks=chunks,
            draft_answer=state.get("draft_answer", ""),
            settings=cfg,
        )
        db.record_a2a_log(
            eid,
            findings.a2a_task_id,
            findings.a2a_context_id,
            cfg.a2a_specialist_url,
            findings.a2a_status,
            duration_ms,
            {"question": state["question"], "chunks_sent": len(chunks)},
            findings.raw_exchange or findings.model_dump(exclude={"raw_exchange"}),
        )
        conflict_dicts = [c.model_dump() for c in findings.conflict_clauses]
        if conflict_dicts:
            db.save_conflicts(eid, conflict_dicts)
        db.record_replay_step(
            eid, "05-06", "contact_a2a_specialist",
            "DONE" if findings.a2a_status == "OK" else "ERROR",
            f"A2A={findings.a2a_status} | task={findings.a2a_task_id or 'n/a'} | conflicts={len(conflict_dicts)}",
            findings.model_dump(exclude={"raw_exchange"}),
        )
        updates = {
            "specialist_findings": findings.model_dump(),
            "a2a_status": findings.a2a_status,
            "conflicts_detected": findings.conflicts_detected,
            "conflict_clauses": conflict_dicts,
            "execution_events": _emit(state, f"05-06 contact_a2a_specialist -> {findings.a2a_status} ({duration_ms}ms)"),
        }
        db.upsert_enquiry({**state, **updates})
        return updates

    # Steps 07-08: CrewAI Response Reviewer
    def review_response(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("retrieved_chunks", [])]
        specialist = SpecialistFindings.model_validate(state.get("specialist_findings", {"summary": ""}))
        rev_count = int(state.get("revision_count", 0))

        decision, duration_ms = reviewer_fn(
            question=state["question"],
            draft_answer=state.get("draft_answer", ""),
            chunks=chunks,
            specialist=specialist,
            evidence_sufficient=bool(state.get("evidence_sufficient", False)),
            revision_count=rev_count,
            max_revision_cycles=cfg.max_revision_cycles,
        )
        db.record_flight(
            eid,
            "Policy Compliance & Quality Reviewer (CrewAI Agent 3)",
            f"review_response (rev={rev_count})",
            duration_ms,
            {"draft_len": len(state.get("draft_answer", "")), "conflicts_detected": specialist.conflicts_detected},
            decision.model_dump(),
        )
        db.record_replay_step(
            eid, "07-08", "review_response", "DONE",
            f"Decision={decision.decision} | factual_conf={decision.factual_confidence:.2f}",
            decision.model_dump(),
        )
        updates = {
            "reviewer_decision": decision.decision,
            "claim_verifications": [cv.model_dump() for cv in decision.claim_verifications],
            "citations": decision.verified_citations or state.get("citations", []),
            "factual_confidence": decision.factual_confidence,
            "revision_instructions": decision.revision_instructions,
            "escalation_reasons": decision.escalation_reasons,
            "reviewer_summary": decision.reviewer_summary,
            "status": "PENDING_HUMAN_APPROVAL" if decision.decision != "REQUEST_REVISION" else "REVISING",
            "execution_events": _emit(state, f"07-08 review_response -> {decision.decision}"),
        }
        db.upsert_enquiry({**state, **updates})
        return updates

    def route_after_reviewer(state: CampusWorkflowState) -> str:
        if state.get("reviewer_decision") == "REQUEST_REVISION":
            return "prepare_revision"
        return "human_approval_gate"

    def prepare_revision(state: CampusWorkflowState) -> CampusWorkflowState:
        next_rev = int(state.get("revision_count", 0)) + 1
        db.log_audit(
            state["enquiry_id"],
            "REVISION_REQUESTED",
            "workflow_router",
            {"revision_count": next_rev, "instructions": state.get("revision_instructions", "")},
        )
        return {
            "revision_count": next_rev,
            "execution_events": _emit(state, f"prepare_revision -> cycle {next_rev}"),
        }

    # Step 09: Human-in-the-Loop Checkpoint
    def human_approval_gate(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        db.upsert_enquiry({**state, "status": "PENDING_HUMAN_APPROVAL", "approval_status": "PENDING"})
        payload = interrupt(
            {
                "enquiry_id": eid,
                "question": state["question"],
                "draft_answer": state.get("draft_answer", ""),
                "conflicts_detected": state.get("conflicts_detected", False),
                "conflict_clauses": state.get("conflict_clauses", []),
                "escalation_reasons": state.get("escalation_reasons", []),
                "citations": state.get("citations", []),
            }
        )
        action = str(payload.get("action", "REJECTED")).upper()
        reviewer = str(payload.get("reviewer_name", "Campus Staff"))
        notes = str(payload.get("reviewer_notes", ""))
        edited = str(payload.get("edited_response") or "")
        rev_comments = str(payload.get("revision_comments") or "")

        db.record_replay_step(
            eid, "09", "human_approval_gate", "DONE",
            f"Human action={action} by {reviewer}",
            {"action": action, "reviewer": reviewer, "notes": notes},
        )
        return {
            "human_action": action,
            "human_reviewer": reviewer,
            "human_notes": notes,
            "edited_response": edited,
            "revision_instructions": rev_comments or notes,
            "execution_events": _emit(state, f"09 human_approval_gate -> {action} by {reviewer}"),
        }

    def route_after_human(state: CampusWorkflowState) -> str:
        action = state.get("human_action", "REJECTED")
        if action == "REJECTED":
            return "record_rejection"
        if action == "REQUEST_REVISION":
            return "prepare_revision"
        if action == "EDITED":
            return "revalidate_edited_response"
        return "finalise_response"

    def record_rejection(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        updates = {
            "approval_status": "REJECTED",
            "status": "REJECTED",
            "final_response": "",
            "delivery_result": {
                "smtp_status": "NOT_SENT_REJECTED",
                "verification_status": "NOT_SENT_REJECTED",
                "verification_detail": "Rejected by human reviewer; email suppressed.",
            },
            "execution_events": _emit(state, "record_rejection -> NOT_SENT_REJECTED"),
        }
        db.log_audit(eid, "HUMAN_REJECTED", state.get("human_reviewer", "Staff"), {"notes": state.get("human_notes", "")})
        db.record_replay_step(eid, "10", "record_rejection", "REJECTED", "Email suppressed (NOT_SENT_REJECTED).", {})
        db.upsert_enquiry({**state, **updates})
        return updates

    def revalidate_edited_node(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        edited = state.get("edited_response", "").strip() or state.get("draft_answer", "")
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("retrieved_chunks", [])]
        specialist = SpecialistFindings.model_validate(state.get("specialist_findings", {"summary": ""}))
        decision, duration_ms = revalidate_fn(
            question=state["question"],
            edited_text=edited,
            chunks=chunks,
            specialist=specialist,
        )
        db.record_flight(
            eid,
            "Quality Reviewer (Edit Revalidation)",
            "revalidate_edited_response",
            duration_ms,
            {"edited_response": edited},
            decision.model_dump(),
        )
        return {
            "draft_answer": edited,
            "final_response": edited,
            "approval_status": "EDITED",
            "claim_verifications": [cv.model_dump() for cv in decision.claim_verifications],
            "citations": decision.verified_citations or state.get("citations", []),
            "factual_confidence": decision.factual_confidence,
            "reviewer_summary": decision.reviewer_summary,
            "execution_events": _emit(state, f"revalidate_edited_response ({duration_ms}ms)"),
        }

    def finalise_response(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        approval_status = "EDITED" if state.get("human_action") == "EDITED" else "APPROVED"
        final_text = state.get("final_response") or state.get("edited_response") or state.get("draft_answer", "")
        db.log_audit(
            eid,
            f"HUMAN_{approval_status}",
            state.get("human_reviewer", "Staff"),
            {"notes": state.get("human_notes", "")},
        )
        return {
            "approval_status": approval_status,
            "final_response": final_text,
            "status": approval_status,
            "execution_events": _emit(state, f"finalise_response -> {approval_status}"),
        }

    # Steps 10-11: n8n Delivery & Independent IMAP Verification
    def trigger_n8n(state: CampusWorkflowState) -> CampusWorkflowState:
        eid = state["enquiry_id"]
        result = deliver_fn(state, db, cfg)
        db.record_replay_step(
            eid, "10-11", "trigger_n8n_and_verify",
            "DONE" if result.get("verification_status") == "VERIFIED" else "WARNING",
            f"smtp={result.get('smtp_status')} | verify={result.get('verification_status')}",
            result,
        )
        final_status = "DELIVERED_VERIFIED" if result.get("verification_status") == "VERIFIED" else state.get("approval_status", "APPROVED")
        updates = {
            "delivery_result": result,
            "status": final_status,
            "execution_events": _emit(state, f"10-11 trigger_n8n -> {result.get('verification_status')}"),
        }
        db.upsert_enquiry({**state, **updates})
        return updates

    builder = StateGraph(CampusWorkflowState)
    builder.add_node("receive_enquiry", receive_enquiry)
    builder.add_node("classify_enquiry", classify_enquiry)
    builder.add_node("retrieve_evidence", retrieve_evidence)
    builder.add_node("invoke_enquiry_agent", invoke_enquiry_agent)
    builder.add_node("contact_a2a_specialist", contact_a2a_specialist)
    builder.add_node("review_response", review_response)
    builder.add_node("prepare_revision", prepare_revision)
    builder.add_node("human_approval_gate", human_approval_gate)
    builder.add_node("record_rejection", record_rejection)
    builder.add_node("revalidate_edited_response", revalidate_edited_node)
    builder.add_node("finalise_response", finalise_response)
    builder.add_node("trigger_n8n", trigger_n8n)

    builder.add_edge(START, "receive_enquiry")
    builder.add_edge("receive_enquiry", "classify_enquiry")
    builder.add_edge("classify_enquiry", "retrieve_evidence")
    builder.add_edge("retrieve_evidence", "invoke_enquiry_agent")
    builder.add_edge("invoke_enquiry_agent", "contact_a2a_specialist")
    builder.add_edge("contact_a2a_specialist", "review_response")
    builder.add_conditional_edges(
        "review_response",
        route_after_reviewer,
        {
            "prepare_revision": "prepare_revision",
            "human_approval_gate": "human_approval_gate",
        },
    )
    builder.add_edge("prepare_revision", "invoke_enquiry_agent")
    builder.add_conditional_edges(
        "human_approval_gate",
        route_after_human,
        {
            "record_rejection": "record_rejection",
            "prepare_revision": "prepare_revision",
            "revalidate_edited_response": "revalidate_edited_node" if False else "revalidate_edited_response",
            "finalise_response": "finalise_response",
        },
    )
    builder.add_edge("record_rejection", END)
    builder.add_edge("revalidate_edited_response", "finalise_response")
    builder.add_edge("finalise_response", "trigger_n8n")
    builder.add_edge("trigger_n8n", END)

    if checkpointer is None:
        ckpt_path = cfg.resolve_path(cfg.langgraph_checkpoints_db_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()

    return builder.compile(checkpointer=checkpointer)


class CampusWorkflowOrchestrator:
    """High-level CAMPUSOS workflow coordinator backed by SQLite + LangGraph SqliteSaver."""

    def __init__(
        self,
        settings: Settings | None = None,
        db: CampusDB | None = None,
        rag_pipeline: CampusRAGPipeline | None = None,
        graph: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or CampusDB(self.settings.resolve_path(self.settings.campusos_db_path))
        self.rag = rag_pipeline or CampusRAGPipeline(settings=self.settings)
        self.graph = graph or build_campus_graph(
            db=self.db,
            rag_pipeline=self.rag,
            settings=self.settings,
        )

    def submit_enquiry(self, submission: EnquirySubmission) -> dict[str, Any]:
        config = {"configurable": {"thread_id": submission.enquiry_id}}
        initial: CampusWorkflowState = {
            "enquiry_id": submission.enquiry_id,
            "created_at": utc_now_iso(),
            "requester_name": submission.requester_name,
            "requester_email": submission.requester_email,
            "student_program": submission.student_program,
            "question": submission.question,
            "is_demo": submission.is_demo,
            "source_channel": submission.source_channel,
            "revision_count": 0,
            "execution_events": [],
        }
        result = self.graph.invoke(initial, config=config)
        if "__interrupt__" in result:
            stored = self.db.get_enquiry(submission.enquiry_id)
            return stored["state"] if stored else result
        return result

    def submit_human_decision(self, enquiry_id: str, decision: HumanReviewDecision) -> dict[str, Any]:
        existing = self.db.get_enquiry(enquiry_id)
        if not existing:
            raise KeyError(f"Enquiry {enquiry_id} not found")
        config = {"configurable": {"thread_id": enquiry_id}}
        resumed = self.graph.invoke(Command(resume=decision.model_dump()), config=config)
        if "__interrupt__" in resumed:
            stored = self.db.get_enquiry(enquiry_id)
            return stored["state"] if stored else resumed
        return resumed

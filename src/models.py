"""Shared Pydantic schemas for Campus Helpdesk Assistant."""

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EnquiryRequest(BaseModel):
    """Incoming student or staff enquiry payload (from n8n webhook, API, or GUI)."""

    enquiry_id: str = Field(default_factory=lambda: f"ENQ-{uuid4().hex[:8].upper()}")
    requester_name: str = Field(..., min_length=1)
    requester_email: str = Field(..., min_length=3)
    question: str = Field(..., min_length=5)
    student_program: str = Field(default="General")
    resume_url: str | None = Field(
        default=None,
        description="Optional n8n Wait node resume URL for HITL callback.",
    )
    source_channel: str = Field(default="api")


class EnquiryClassification(BaseModel):
    """Structured output produced by the CrewAI Enquiry Agent."""

    category: Literal["attendance", "examinations", "fees", "library", "mixed", "out_of_scope"]
    intent_summary: str
    search_queries: list[str] = Field(default_factory=list)
    is_exceptional_request: bool = False
    exceptional_indicators: list[str] = Field(default_factory=list)


class RetrievedPassage(BaseModel):
    """A single RAG-retrieved passage with page and section metadata."""

    chunk_id: str
    source_file: str
    doc_id: str
    doc_title: str
    effective_date: str
    page: int
    section: str
    text: str
    relevance_score: float

    @property
    def citation(self) -> str:
        return f"[{self.source_file}, p. {self.page}, {self.section}]"


class PolicyConflict(BaseModel):
    """Represents a detected conflict between two campus circulars or handbooks."""

    conflict_id: str
    topic: str
    severity: Literal["high", "medium", "low"] = "high"
    source_a: str
    rule_a: str
    source_b: str
    rule_b: str
    resolution_status: Literal["unresolved", "superseded_needs_confirmation", "resolved"] = "unresolved"
    explanation: str


class SpecialistAssessment(BaseModel):
    """Structured result returned by the A2A Policy Specialist process."""

    a2a_task_id: str = ""
    a2a_context_id: str = ""
    agent_name: str = "Campus Policy Specialist (A2A)"
    summary: str
    applicable_rules: list[str] = Field(default_factory=list)
    conflicts: list[PolicyConflict] = Field(default_factory=list)
    missing_evidence: bool = False
    missing_evidence_reason: str = ""
    is_exceptional_case: bool = False
    requires_human_approval: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[str] = Field(default_factory=list)
    raw_a2a_exchange: dict[str, Any] = Field(default_factory=dict)


class ReviewedResponse(BaseModel):
    """Structured output produced by the CrewAI Response Reviewer Agent."""

    draft_response: str
    citations_used: list[str] = Field(default_factory=list)
    grounding_verified: bool = True
    reviewer_notes: str = ""
    recommend_human_approval: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)


class HumanDecisionRequest(BaseModel):
    """Staff approval or rejection payload."""

    decision: Literal["approve", "reject"]
    reviewer_name: str = Field(..., min_length=1)
    reviewer_notes: str = ""
    edited_response: str | None = None


TicketStatus = Literal[
    "PROCESSING",
    "PENDING_HUMAN_APPROVAL",
    "APPROVED_AUTO",
    "APPROVED_BY_STAFF",
    "REJECTED_BY_STAFF",
    "FAILED",
]


class TicketRecord(BaseModel):
    """Persisted helpdesk ticket with full RAG, A2A, conflict, and HITL audit trail."""

    ticket_id: str
    enquiry_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    requester_name: str
    requester_email: str
    question: str
    student_program: str = "General"
    source_channel: str = "api"
    status: TicketStatus = "PROCESSING"
    category: str = ""
    classification: dict[str, Any] = Field(default_factory=dict)
    retrieved_passages: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    specialist_assessment: dict[str, Any] = Field(default_factory=dict)
    a2a_exchange: dict[str, Any] = Field(default_factory=dict)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    missing_evidence: bool = False
    requires_human_approval: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    draft_response: str = ""
    final_response: str = ""
    reviewer_notes: str = ""
    human_decision: str | None = None
    human_reviewer: str | None = None
    human_decision_notes: str | None = None
    resume_url: str | None = None
    n8n_callback_status: str | None = None
    email_subject: str = ""

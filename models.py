"""Pydantic data contracts for CAMPUSOS – Intelligent Campus Operations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def _coerce_confidence(val: Any) -> float:
    if isinstance(val, (int, float)):
        v = float(val)
        return round(v / 100.0 if v > 1.0 else max(0.0, min(1.0, v)), 4)
    if isinstance(val, str):
        s = val.strip().upper()
        mapping = {"HIGH": 0.9, "MEDIUM": 0.65, "MODERATE": 0.65, "LOW": 0.3}
        if s in mapping:
            return mapping[s]
        s_num = s.rstrip("%").strip()
        v = float(s_num)
        return round(v / 100.0 if (v > 1.0 or "%" in s) else max(0.0, min(1.0, v)), 4)
    return 0.75


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


EnquiryCategory = Literal[
    "Attendance",
    "Examination",
    "Fees",
    "Library",
    "Academic & Administrative",
    "Out of Scope",
]

ClaimStatus = Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED"]

ReviewerDecisionType = Literal[
    "REQUEST_REVISION",
    "ESCALATE_TO_HUMAN",
    "APPROVE_FOR_HUMAN_REVIEW",
]

HumanActionType = Literal[
    "APPROVED",
    "EDITED",
    "REQUEST_REVISION",
    "REJECTED",
]


class EnquirySubmission(BaseModel):
    enquiry_id: str = Field(default_factory=lambda: f"ENQ-{uuid4().hex[:8].upper()}")
    requester_name: str = Field(..., min_length=1)
    requester_email: str = Field(..., min_length=3)
    student_program: str = Field(default="B.Tech (UG)")
    question: str = Field(..., min_length=5)
    is_demo: bool = False
    source_channel: str = "streamlit"


class RetrievedChunk(BaseModel):
    chunk_id: str
    filename: str
    version: str = "2026.1"
    page_number: int = 1
    section_heading: str = "General"
    publication_date: str = "Unknown"
    effective_date: str = "Unknown"
    text: str
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    keyword_coverage: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def citation(self) -> str:
        return f"[Source: {self.filename}, Page {self.page_number}, {self.section_heading}]"


class EnquiryAnalysisOutput(BaseModel):
    """Structured output from CrewAI Agent 1 (Student Enquiry Analyst)."""

    draft_answer: str
    citations: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    specialist_handoff_notes: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _parse_conf(cls, v: Any) -> float:
        return _coerce_confidence(v)


class ConflictClause(BaseModel):
    conflict_id: str
    topic: str
    severity: Literal["high", "medium", "low"] = "high"
    doc_a: str
    doc_a_version: str = ""
    doc_a_effective_date: str = ""
    clause_a: str
    doc_b: str
    doc_b_version: str = ""
    doc_b_effective_date: str = ""
    clause_b: str
    authoritative_status: Literal[
        "UNRESOLVED_CONFLICT",
        "NEEDS_STAFF_DETERMINATION",
        "RESOLVED",
    ] = "UNRESOLVED_CONFLICT"
    explanation: str


class SpecialistFindings(BaseModel):
    """Structured result from the separate-process A2A Policy Specialist."""

    a2a_task_id: str = ""
    a2a_context_id: str = ""
    a2a_status: Literal["OK", "ERROR", "SKIPPED_NO_EVIDENCE"] = "OK"
    summary: str
    applicable_clauses: list[str] = Field(default_factory=list)
    conflicts_detected: bool = False
    conflict_clauses: list[ConflictClause] = Field(default_factory=list)
    missing_evidence: bool = False
    missing_evidence_reason: str = ""
    requires_escalation: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    raw_exchange: dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence", mode="before")
    @classmethod
    def _parse_conf(cls, v: Any) -> float:
        return _coerce_confidence(v)


class ClaimVerification(BaseModel):
    claim: str
    status: ClaimStatus
    citation: str = ""
    evidence_snippet: str = ""
    notes: str = ""


class ReviewerDecision(BaseModel):
    """Structured output from CrewAI Agent 3 (Response Quality Reviewer)."""

    decision: ReviewerDecisionType
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    verified_citations: list[str] = Field(default_factory=list)
    factual_confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @field_validator("factual_confidence", mode="before")
    @classmethod
    def _parse_conf(cls, v: Any) -> float:
        return _coerce_confidence(v)
    revision_instructions: str = ""
    escalation_reasons: list[str] = Field(default_factory=list)
    reviewer_summary: str = ""


class HumanReviewDecision(BaseModel):
    action: HumanActionType
    reviewer_name: str = Field(..., min_length=1)
    reviewer_notes: str = ""
    edited_response: str | None = None
    revision_comments: str | None = None

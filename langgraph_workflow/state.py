"""LangGraph shared state schema for CAMPUSOS."""

from __future__ import annotations

from typing import Any, TypedDict


class CampusWorkflowState(TypedDict, total=False):
    enquiry_id: str
    created_at: str
    requester_name: str
    requester_email: str
    student_program: str
    question: str
    is_demo: bool
    source_channel: str

    # Step 02
    category: str
    keywords: list[str]

    # Step 03
    retrieved_chunks: list[dict[str, Any]]
    citations: list[str]
    max_similarity: float
    keyword_coverage: float
    evidence_sufficient: bool
    insufficiency_reason: str

    # Step 04 + Revision loop
    revision_count: int
    revision_instructions: str
    draft_answer: str
    key_points: list[str]
    specialist_handoff_notes: str
    analyst_confidence: float

    # Steps 05-06 (A2A)
    specialist_findings: dict[str, Any]
    a2a_status: str
    conflicts_detected: bool
    conflict_clauses: list[dict[str, Any]]

    # Steps 07-08 (Reviewer)
    reviewer_decision: str
    claim_verifications: list[dict[str, Any]]
    factual_confidence: float
    escalation_reasons: list[str]
    reviewer_summary: str

    # Step 09 (HITL)
    approval_status: str
    human_action: str
    human_reviewer: str
    human_notes: str
    edited_response: str
    final_response: str

    # Steps 10-11 (n8n + IMAP)
    delivery_result: dict[str, Any]
    status: str
    execution_events: list[str]

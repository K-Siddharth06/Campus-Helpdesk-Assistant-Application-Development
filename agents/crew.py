"""CrewAI Agents 1 & 3 plus enquiry classification for CAMPUSOS."""

from __future__ import annotations

import json
import time
from typing import Any

from config import ensure_crewai_env, get_crewai_llm
from models import (
    ClaimVerification,
    EnquiryAnalysisOutput,
    RetrievedChunk,
    ReviewerDecision,
    SpecialistFindings,
)
from utils import extract_json_block, extract_keywords

ensure_crewai_env()

from crewai import Agent, Crew, Process, Task  # noqa: E402


CATEGORY_KEYWORDS = {
    "Attendance": {"attendance", "condonation", "medical", "debar", "debarred", "percentage", "leave", "75%", "80%"},
    "Examination": {"exam", "examination", "hall", "ticket", "re-evaluation", "reevaluation", "supplementary", "marks", "result"},
    "Fees": {"fee", "fees", "tuition", "scholarship", "late", "penalty", "refund", "waiver", "withdrawal", "installment"},
    "Library": {"library", "book", "books", "borrow", "loan", "overdue", "fine", "lost", "journal", "ieee", "sso"},
}


def classify_enquiry_intent(question: str) -> tuple[str, list[str]]:
    """Classify enquiry into one of the 6 CAMPUSOS categories and extract search keywords."""
    q_lower = question.lower()
    scores: dict[str, int] = {}
    for cat, kws in CATEGORY_KEYWORDS.items():
        scores[cat] = sum(1 for kw in kws if kw in q_lower)
    nonzero = [(cat, s) for cat, s in scores.items() if s > 0]
    keywords = sorted(extract_keywords(question))
    if not nonzero:
        return "Out of Scope", keywords
    if len(nonzero) > 1:
        # Pick highest or Academic & Administrative if cross-cutting
        nonzero.sort(key=lambda x: x[1], reverse=True)
        if nonzero[0][1] == nonzero[1][1]:
            return "Academic & Administrative", keywords
    return max(nonzero, key=lambda x: x[1])[0], keywords


def build_enquiry_analyst_agent(llm: Any | None = None) -> Agent:
    return Agent(
        role="Student Enquiry Analyst",
        goal=(
            "Draft accurate, empathetic, policy-grounded answers to student enquiries using ONLY "
            "retrieved chunks, embedding exact [Source: Filename, Page X, Section Y] citations and "
            "clear specialist handoff notes."
        ),
        backstory=(
            "You are Agent 1 (Student Enquiry Analyst) for the Campus Helpdesk Assistant. You never invent rules not present "
            "in retrieved campus documents. When revising after reviewer or staff feedback, you "
            "address every requested correction explicitly."
        ),
        llm=llm or get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def build_quality_reviewer_agent(llm: Any | None = None) -> Agent:
    return Agent(
        role="Policy Compliance and Response Quality Reviewer",
        goal=(
            "Audit every claim in the Student Enquiry Analyst's draft as SUPPORTED, PARTIAL, or "
            "UNSUPPORTED against retrieved evidence, verify citations, factor in A2A Specialist "
            "findings, and decide REQUEST_REVISION, ESCALATE_TO_HUMAN, or APPROVE_FOR_HUMAN_REVIEW."
        ),
        backstory=(
            "You are Agent 3 (Policy Compliance and Response Quality Reviewer) for the Campus Helpdesk Assistant. You guard "
            "against unsupported claims, silent conflict resolution, or missing citations."
        ),
        llm=llm or get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def run_enquiry_analyst(
    question: str,
    requester_name: str,
    category: str,
    chunks: list[RetrievedChunk],
    evidence_sufficient: bool,
    insufficiency_reason: str = "",
    revision_instructions: str = "",
    llm: Any | None = None,
) -> tuple[EnquiryAnalysisOutput, int]:
    """Run CrewAI Agent 1 (Student Enquiry Analyst) and return structured output + duration_ms."""
    t0 = time.perf_counter()
    if not chunks or not evidence_sufficient:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return (
            EnquiryAnalysisOutput(
                draft_answer=(
                    f"Dear {requester_name},\n\n"
                    "Thank you for contacting the Campus Helpdesk Assistant. We could not locate sufficient authoritative "
                    "policy documentation covering your enquiry in the current knowledge base. "
                    f"({insufficiency_reason or 'No matching policy clauses found.'})\n\n"
                    "Your enquiry has been logged in the Unanswered Questions Vault and escalated to "
                    "Academic/Administrative staff for manual review."
                ),
                citations=[],
                key_points=["Insufficient documentary evidence in knowledge base", "Escalated to human staff"],
                specialist_handoff_notes=insufficiency_reason or "Missing evidence; specialist audit skipped.",
                confidence=0.15,
            ),
            elapsed,
        )

    evidence_text = "\n\n".join(
        f"[{i}] {ch.citation} (Version: {ch.version}, Effective: {ch.effective_date}, Sim: {ch.similarity})\n{ch.text}"
        for i, ch in enumerate(chunks, start=1)
    )
    rev_block = f"\n\nREVISION FEEDBACK TO ADDRESS:\n{revision_instructions}" if revision_instructions else ""

    agent = build_enquiry_analyst_agent(llm=llm)
    task = Task(
        description=(
            f"Prepare a grounded response addressed to {requester_name} for this student enquiry.\n\n"
            f"CATEGORY: {category}\n"
            f"QUESTION: {question}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_text}"
            f"{rev_block}\n\n"
            "REQUIREMENTS:\n"
            "- Ground EVERY claim in the retrieved evidence.\n"
            "- Include inline citations formatted EXACTLY like [Source: Filename.pdf, Page X, Section Y].\n"
            "- If different versions or circulars show conflicting thresholds/rules, present BOTH clearly "
            "with citations and note that staff confirmation is required.\n"
            "- Return ONLY valid JSON matching:\n"
            "{\n"
            '  "draft_answer": "complete polite answer with inline [Source: ...] citations",\n'
            '  "citations": ["[Source: Filename.pdf, Page X, Section Y]"],\n'
            '  "key_points": ["bullet 1", "bullet 2"],\n'
            '  "specialist_handoff_notes": "notes for the A2A Policy Specialist",\n'
            '  "confidence": 0.85\n'
            "}"
        ),
        expected_output="Valid JSON matching EnquiryAnalysisOutput.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    raw = str(crew.kickoff())
    parsed = extract_json_block(raw)
    out = EnquiryAnalysisOutput.model_validate(parsed)
    if not out.citations:
        out.citations = list(dict.fromkeys(c.citation for c in chunks))
    elapsed = int((time.perf_counter() - t0) * 1000)
    return out, elapsed


def run_response_quality_reviewer(
    question: str,
    draft_answer: str,
    chunks: list[RetrievedChunk],
    specialist: SpecialistFindings,
    evidence_sufficient: bool,
    revision_count: int,
    max_revision_cycles: int,
    llm: Any | None = None,
) -> tuple[ReviewerDecision, int]:
    """Run CrewAI Agent 3 (Policy Compliance and Response Quality Reviewer)."""
    t0 = time.perf_counter()
    if not evidence_sufficient or specialist.missing_evidence:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return (
            ReviewerDecision(
                decision="ESCALATE_TO_HUMAN",
                claim_verifications=[
                    ClaimVerification(
                        claim="Documentary evidence unavailable for this enquiry.",
                        status="UNSUPPORTED",
                        notes="Logged in Unanswered Questions Vault; requires human staff action.",
                    )
                ],
                verified_citations=[],
                factual_confidence=0.15,
                escalation_reasons=["Insufficient documentary evidence in knowledge base"],
                reviewer_summary="Escalated due to missing policy evidence.",
            ),
            elapsed,
        )

    evidence_text = "\n\n".join(
        f"{ch.citation} (Sim: {ch.similarity}): {ch.text}" for ch in chunks
    )
    spec_json = specialist.model_dump_json(indent=2, exclude={"raw_exchange"})

    agent = build_quality_reviewer_agent(llm=llm)
    task = Task(
        description=(
            "Audit the Student Enquiry Analyst's draft answer claim by claim against the retrieved "
            "evidence and A2A Policy Specialist findings.\n\n"
            f"QUESTION: {question}\n\n"
            f"DRAFT ANSWER:\n{draft_answer}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_text}\n\n"
            f"A2A SPECIALIST FINDINGS:\n{spec_json}\n\n"
            f"REVISION CYCLE: {revision_count} of max {max_revision_cycles}\n\n"
            "DECISION RULES:\n"
            "- Evaluate each factual claim as SUPPORTED, PARTIAL, or UNSUPPORTED.\n"
            "- Choose REQUEST_REVISION ONLY if claims are unsupported/uncited AND conflicts_detected is false "
            "AND revision_count < max_revision_cycles.\n"
            "- Choose ESCALATE_TO_HUMAN if specialist.conflicts_detected is true, specialist.a2a_status != 'OK', "
            "or specialist.requires_escalation is true, or revision cycles are exhausted.\n"
            "- Choose APPROVE_FOR_HUMAN_REVIEW if all claims are SUPPORTED, citations are valid, and no "
            "unresolved conflicts exist.\n\n"
            "Return ONLY valid JSON matching:\n"
            "{\n"
            '  "decision": "REQUEST_REVISION|ESCALATE_TO_HUMAN|APPROVE_FOR_HUMAN_REVIEW",\n'
            '  "claim_verifications": [\n'
            '    {"claim": "string", "status": "SUPPORTED|PARTIAL|UNSUPPORTED", "citation": "string", "evidence_snippet": "string", "notes": "string"}\n'
            "  ],\n"
            '  "verified_citations": ["[Source: File.pdf, Page X, Section Y]"],\n'
            '  "factual_confidence": 0.9,\n'
            '  "revision_instructions": "",\n'
            '  "escalation_reasons": ["string"],\n'
            '  "reviewer_summary": "concise audit verdict"\n'
            "}"
        ),
        expected_output="Valid JSON matching ReviewerDecision.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    raw = str(crew.kickoff())
    parsed = extract_json_block(raw)
    decision = ReviewerDecision.model_validate(parsed)

    # Guardrails: enforce A2A conflict/error escalation & max revision cycle cap
    reasons = list(decision.escalation_reasons)
    if specialist.a2a_status != "OK":
        decision.decision = "ESCALATE_TO_HUMAN"
        reasons.extend(specialist.escalation_reasons or ["A2A specialist error"])
    elif specialist.conflicts_detected or specialist.requires_escalation:
        decision.decision = "ESCALATE_TO_HUMAN"
        reasons.extend(specialist.escalation_reasons)
    elif decision.decision == "REQUEST_REVISION" and revision_count >= max_revision_cycles:
        decision.decision = "ESCALATE_TO_HUMAN"
        reasons.append(f"Maximum revision cycles ({max_revision_cycles}) reached")

    decision.escalation_reasons = list(dict.fromkeys(r for r in reasons if r))
    if not decision.verified_citations:
        decision.verified_citations = specialist.citations or [c.citation for c in chunks]
    elapsed = int((time.perf_counter() - t0) * 1000)
    return decision, elapsed


def revalidate_edited_response(
    question: str,
    edited_text: str,
    chunks: list[RetrievedChunk],
    specialist: SpecialistFindings,
    llm: Any | None = None,
) -> tuple[ReviewerDecision, int]:
    """Re-verify staff-edited response claims and citations before finalization."""
    t0 = time.perf_counter()
    if not chunks:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return (
            ReviewerDecision(
                decision="APPROVE_FOR_HUMAN_REVIEW",
                claim_verifications=[
                    ClaimVerification(
                        claim="Staff-authored response (no corpus chunks available).",
                        status="PARTIAL",
                        notes="Explicitly authored by human staff reviewer.",
                    )
                ],
                verified_citations=[],
                factual_confidence=0.7,
                reviewer_summary="Staff edit recorded without corpus chunks.",
            ),
            elapsed,
        )

    evidence_text = "\n\n".join(f"{ch.citation}: {ch.text}" for ch in chunks)
    agent = build_quality_reviewer_agent(llm=llm)
    task = Task(
        description=(
            "Revalidate this staff-edited response against the retrieved policy evidence.\n\n"
            f"QUESTION: {question}\n\n"
            f"STAFF-EDITED RESPONSE:\n{edited_text}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_text}\n\n"
            "Return ONLY valid JSON matching:\n"
            "{\n"
            '  "decision": "APPROVE_FOR_HUMAN_REVIEW",\n'
            '  "claim_verifications": [\n'
            '    {"claim": "string", "status": "SUPPORTED|PARTIAL|UNSUPPORTED", "citation": "string", "evidence_snippet": "string", "notes": "string"}\n'
            "  ],\n"
            '  "verified_citations": ["[Source: File.pdf, Page X, Section Y]"],\n'
            '  "factual_confidence": 0.92,\n'
            '  "reviewer_summary": "concise audit verdict"\n'
            "}"
        ),
        expected_output="Valid JSON matching ReviewerDecision.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    raw = str(crew.kickoff())
    parsed = extract_json_block(raw)
    parsed["decision"] = "APPROVE_FOR_HUMAN_REVIEW"
    decision = ReviewerDecision.model_validate(parsed)
    elapsed = int((time.perf_counter() - t0) * 1000)
    return decision, elapsed

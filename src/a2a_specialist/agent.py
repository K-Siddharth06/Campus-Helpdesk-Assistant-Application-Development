"""CrewAI Policy Specialist Agent that evaluates RAG passages and detects circular conflicts."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from src.config import Settings, ensure_crewai_env, get_crewai_llm, get_settings
from src.models import PolicyConflict, RetrievedPassage, SpecialistAssessment

ensure_crewai_env()

from crewai import Agent, Crew, Process, Task  # noqa: E402


class _SpecialistOutputSchema(BaseModel):
    summary: str = Field(..., description="Concise policy assessment grounded only in passages.")
    applicable_rules: list[str] = Field(default_factory=list)
    conflicts: list[PolicyConflict] = Field(default_factory=list)
    missing_evidence: bool = False
    missing_evidence_reason: str = ""
    is_exceptional_case: bool = False
    requires_human_approval: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    citations: list[str] = Field(default_factory=list)


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def build_policy_specialist_agent(llm: Any | None = None) -> Agent:
    """Create the CrewAI Policy Specialist Agent."""
    return Agent(
        role="Campus Policy & Conflict Resolution Specialist",
        goal=(
            "Analyze campus enquiries against retrieved college handbooks and circulars, "
            "identify applicable rules with exact source/page/section citations, flag "
            "conflicting circulars or missing evidence, and recommend human staff review "
            "whenever policies conflict, evidence is insufficient, or an exception is requested."
        ),
        backstory=(
            "You are the senior academic and administrative policy specialist at the institute. "
            "You never invent rules not present in the retrieved passages. Whenever a newer "
            "circular modifies or contradicts an older handbook, or leaves edge cases ambiguous, "
            "you explicitly document the conflict and escalate to human staff."
        ),
        llm=llm or get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def analyze_with_policy_specialist(
    question: str,
    classification: dict[str, Any],
    passages: list[RetrievedPassage],
    settings: Settings | None = None,
    llm: Any | None = None,
) -> SpecialistAssessment:
    """Run the CrewAI Policy Specialist Agent over retrieved RAG passages."""
    cfg = settings or get_settings()

    if not passages:
        return SpecialistAssessment(
            summary=(
                "No sufficiently relevant policy passages were retrieved from the campus "
                "document repository to answer this enquiry."
            ),
            applicable_rules=[],
            conflicts=[],
            missing_evidence=True,
            missing_evidence_reason=(
                "Zero passages met the minimum RAG relevance threshold "
                f"({cfg.rag_min_relevance})."
            ),
            is_exceptional_case=bool(classification.get("is_exceptional_request", False)),
            requires_human_approval=True,
            escalation_reasons=["Missing documentary evidence in campus policy corpus"],
            confidence=0.1,
            citations=[],
        )

    formatted_passages = []
    available_citations: list[str] = []
    for idx, p in enumerate(passages, start=1):
        cit = p.citation
        available_citations.append(cit)
        formatted_passages.append(
            f"[Passage {idx}] Citation: {cit} | DocID: {p.doc_id} | "
            f"Effective: {p.effective_date} | Score: {p.relevance_score}\n{p.text}"
        )
    passages_block = "\n\n".join(formatted_passages)

    agent = build_policy_specialist_agent(llm=llm)
    task = Task(
        description=(
            "Evaluate the following campus helpdesk enquiry using ONLY the retrieved policy passages below.\n\n"
            f"ENQUIRY QUESTION:\n{question}\n\n"
            f"ENQUIRY INTAKE CLASSIFICATION:\n{json.dumps(classification, indent=2)}\n\n"
            f"RETRIEVED POLICY PASSAGES:\n{passages_block}\n\n"
            "INSTRUCTIONS:\n"
            "1. Extract every applicable rule and cite its exact source file, page, and section from the passages.\n"
            "2. Check carefully if two documents or circulars contradict each other (e.g., an older handbook vs "
            "a newer circular, different numeric thresholds, waived vs mandatory fees, or pending Senate clarification).\n"
            "3. Determine if evidence is missing or incomplete for any part of the user's question.\n"
            "4. Determine if the user is asking for an exception, condonation, waiver, or borderline/ambiguous case.\n"
            "5. Set requires_human_approval = true if ANY conflict is unresolved/ambiguous, evidence is missing, "
            "or the request is an exceptional/borderline case.\n"
            "6. Return ONLY valid JSON matching this schema:\n"
            "{\n"
            '  "summary": "string",\n'
            '  "applicable_rules": ["rule with [source, p. X, Section Y]"],\n'
            '  "conflicts": [\n'
            "    {\n"
            '      "conflict_id": "CONF-1",\n'
            '      "topic": "string",\n'
            '      "severity": "high|medium|low",\n'
            '      "source_a": "citation A",\n'
            '      "rule_a": "string",\n'
            '      "source_b": "citation B",\n'
            '      "rule_b": "string",\n'
            '      "resolution_status": "unresolved|superseded_needs_confirmation|resolved",\n'
            '      "explanation": "string"\n'
            "    }\n"
            "  ],\n"
            '  "missing_evidence": false,\n'
            '  "missing_evidence_reason": "",\n'
            '  "is_exceptional_case": false,\n'
            '  "requires_human_approval": false,\n'
            '  "escalation_reasons": ["string"],\n'
            '  "confidence": 0.9,\n'
            '  "citations": ["[file.pdf, p. 1, Section 1.1]"]\n'
            "}"
        ),
        expected_output="A single valid JSON object conforming to SpecialistAssessment.",
        agent=agent,
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )
    crew_result = crew.kickoff()
    raw_text = str(crew_result)

    parsed_dict = _extract_json_block(raw_text)
    parsed = _SpecialistOutputSchema.model_validate(parsed_dict)

    # Enforce escalation invariants so critical cases never bypass human review
    escalation_reasons = list(parsed.escalation_reasons)
    requires_human = parsed.requires_human_approval
    if parsed.missing_evidence:
        requires_human = True
        if not any("missing" in r.lower() or "evidence" in r.lower() for r in escalation_reasons):
            escalation_reasons.append(parsed.missing_evidence_reason or "Missing documentary evidence")
    if any(c.resolution_status != "resolved" for c in parsed.conflicts):
        requires_human = True
        if not any("conflict" in r.lower() for r in escalation_reasons):
            escalation_reasons.append("Conflicting policy circulars require staff confirmation")
    if parsed.is_exceptional_case or classification.get("is_exceptional_request"):
        requires_human = True
        if not any("exception" in r.lower() or "condonation" in r.lower() or "waiver" in r.lower() for r in escalation_reasons):
            escalation_reasons.append("Exceptional or discretionary student request")

    citations = parsed.citations or list(dict.fromkeys(available_citations))

    return SpecialistAssessment(
        summary=parsed.summary,
        applicable_rules=parsed.applicable_rules,
        conflicts=parsed.conflicts,
        missing_evidence=parsed.missing_evidence,
        missing_evidence_reason=parsed.missing_evidence_reason,
        is_exceptional_case=parsed.is_exceptional_case or bool(classification.get("is_exceptional_request")),
        requires_human_approval=requires_human,
        escalation_reasons=list(dict.fromkeys(escalation_reasons)),
        confidence=parsed.confidence,
        citations=citations,
    )

"""Policy Specialist Agent (CrewAI Agent 2) & analyze_policy_evidence()."""

from __future__ import annotations

import json
from typing import Any

from config import Settings, ensure_crewai_env, get_crewai_llm, get_settings
from models import ConflictClause, RetrievedChunk, SpecialistFindings
from utils import extract_json_block

ensure_crewai_env()

from crewai import Agent, Crew, Process, Task  # noqa: E402


def build_policy_specialist_agent(llm: Any | None = None) -> Agent:
    return Agent(
        role="Campus Helpdesk Policy Specialist & Conflict Auditor",
        goal=(
            "Inspect retrieved campus policy passages across document versions, publication "
            "dates, effective dates, and numeric/eligibility clauses; detect conflicts between "
            "policies without assuming newer documents automatically override older cohorts; "
            "and recommend human staff escalation for conflicts, gaps, or exceptions."
        ),
        backstory=(
            "You are the institute's senior Policy Specialist operating as an independent A2A "
            "service. You compare clauses rigorously across documents (e.g. Attendance_Policy_2025.pdf "
            "vs Attendance_Policy_2026.pdf) and flag conflicts for staff determination."
        ),
        llm=llm or get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def analyze_policy_evidence(
    question: str,
    category: str,
    chunks: list[RetrievedChunk],
    draft_answer: str = "",
    settings: Settings | None = None,
    llm: Any | None = None,
) -> SpecialistFindings:
    """Analyze retrieved evidence for version conflicts, date mismatches, and escalations."""
    cfg = settings or get_settings()
    if not chunks:
        return SpecialistFindings(
            a2a_status="SKIPPED_NO_EVIDENCE",
            summary="No policy chunks supplied to Policy Specialist.",
            missing_evidence=True,
            missing_evidence_reason="Zero chunks retrieved.",
            requires_escalation=True,
            escalation_reasons=["Missing documentary evidence"],
            confidence=0.1,
        )

    evidence_lines = []
    citations = []
    for idx, ch in enumerate(chunks, start=1):
        cit = ch.citation
        citations.append(cit)
        evidence_lines.append(
            f"[Evidence {idx}] {cit} | Version: {ch.version} | Published: {ch.publication_date} | "
            f"Effective: {ch.effective_date} | Sim: {ch.similarity} | KwCov: {ch.keyword_coverage}\n{ch.text}"
        )
    evidence_block = "\n\n".join(evidence_lines)

    agent = build_policy_specialist_agent(llm=llm)
    task = Task(
        description=(
            "Perform a rigorous policy and conflict audit for the student enquiry below.\n\n"
            f"CATEGORY: {category}\n"
            f"ENQUIRY QUESTION: {question}\n\n"
            f"DRAFT ANSWER FROM ENQUIRY ANALYST:\n{draft_answer or '(none yet)'}\n\n"
            f"RETRIEVED POLICY PASSAGES:\n{evidence_block}\n\n"
            "INSTRUCTIONS:\n"
            "1. Compare document versions, effective dates, and numeric/eligibility clauses.\n"
            "2. If two documents or clauses conflict (e.g., 75%/65%-74% condonation in 2025 vs 80%/<75% "
            "debarment in 2026, or INR 500 vs INR 1000 re-evaluation fee, or fee late penalty vs waiver), "
            "DO NOT assume the newer document automatically overrides the older one for all cohorts — "
            "set conflicts_detected=true and record each ConflictClause with authoritative_status='UNRESOLVED_CONFLICT'.\n"
            "3. Check if evidence is missing for any aspect of the question.\n"
            "4. Set requires_escalation=true if conflicts_detected, missing_evidence, or discretionary exception.\n"
            "5. Return ONLY valid JSON matching:\n"
            "{\n"
            '  "summary": "concise specialist assessment",\n'
            '  "applicable_clauses": ["clause summary with [Source: File, Page X, Section Y]"],\n'
            '  "conflicts_detected": false,\n'
            '  "conflict_clauses": [\n'
            "    {\n"
            '      "conflict_id": "CONF-1",\n'
            '      "topic": "string",\n'
            '      "severity": "high|medium|low",\n'
            '      "doc_a": "filename A",\n'
            '      "doc_a_version": "version A",\n'
            '      "doc_a_effective_date": "date A",\n'
            '      "clause_a": "string",\n'
            '      "doc_b": "filename B",\n'
            '      "doc_b_version": "version B",\n'
            '      "doc_b_effective_date": "date B",\n'
            '      "clause_b": "string",\n'
            '      "authoritative_status": "UNRESOLVED_CONFLICT",\n'
            '      "explanation": "string"\n'
            "    }\n"
            "  ],\n"
            '  "missing_evidence": false,\n'
            '  "missing_evidence_reason": "",\n'
            '  "requires_escalation": false,\n'
            '  "escalation_reasons": ["string"],\n'
            '  "citations": ["[Source: File, Page X, Section Y]"],\n'
            '  "confidence": 0.9\n'
            "}"
        ),
        expected_output="Valid JSON matching SpecialistFindings.",
        agent=agent,
    )

    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    raw = str(crew.kickoff())
    parsed = extract_json_block(raw)

    conflicts = [ConflictClause.model_validate(c) for c in parsed.get("conflict_clauses", [])]
    conflicts_detected = bool(parsed.get("conflicts_detected", False)) or len(conflicts) > 0
    missing_evidence = bool(parsed.get("missing_evidence", False))
    requires_escalation = bool(parsed.get("requires_escalation", False)) or conflicts_detected or missing_evidence
    escalation_reasons = list(parsed.get("escalation_reasons", []))
    if conflicts_detected and not any("conflict" in r.lower() for r in escalation_reasons):
        escalation_reasons.append("Conflicting policy clauses detected across document versions")
    if missing_evidence and not any("missing" in r.lower() or "evidence" in r.lower() for r in escalation_reasons):
        escalation_reasons.append(parsed.get("missing_evidence_reason") or "Missing documentary evidence")

    return SpecialistFindings(
        a2a_status="OK",
        summary=str(parsed.get("summary", "")),
        applicable_clauses=list(parsed.get("applicable_clauses", [])),
        conflicts_detected=conflicts_detected,
        conflict_clauses=conflicts,
        missing_evidence=missing_evidence,
        missing_evidence_reason=str(parsed.get("missing_evidence_reason", "")),
        requires_escalation=requires_escalation,
        escalation_reasons=list(dict.fromkeys(escalation_reasons)),
        citations=list(parsed.get("citations") or dict.fromkeys(citations)),
        confidence=float(parsed.get("confidence", 0.8)),
    )

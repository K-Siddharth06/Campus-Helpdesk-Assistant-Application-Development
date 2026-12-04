"""CrewAI Enquiry Agent and Response Reviewer Agent collaborating on campus enquiries."""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import ensure_crewai_env, get_crewai_llm
from src.models import (
    EnquiryClassification,
    RetrievedPassage,
    ReviewedResponse,
    SpecialistAssessment,
)

ensure_crewai_env()

from crewai import Agent, Crew, Process, Task  # noqa: E402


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


def build_enquiry_agent(llm: Any | None = None) -> Agent:
    """Create the CrewAI Enquiry Agent."""
    return Agent(
        role="Campus Helpdesk Enquiry Agent",
        goal=(
            "Triage incoming student and staff questions across attendance, examinations, "
            "fees, and library rules, formulate precise RAG search queries, flag exceptional "
            "or discretionary requests, and draft clear student-facing answers."
        ),
        backstory=(
            "You are the front-desk Campus Helpdesk Enquiry specialist. You understand "
            "academic calendars, lab vs theory courses, fee waivers, library circulation, "
            "and when a request is an exceptional case needing staff review."
        ),
        llm=llm or get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def build_response_reviewer_agent(llm: Any | None = None) -> Agent:
    """Create the CrewAI Response Reviewer Agent."""
    return Agent(
        role="Academic Compliance & Response Reviewer",
        goal=(
            "Audit every draft helpdesk response against retrieved RAG passages and the "
            "A2A Policy Specialist assessment, verify explicit [source, p. X, Section Y] "
            "citations, enforce conflict/missing-evidence disclosures, and decide whether "
            "human staff approval is mandatory before sending."
        ),
        backstory=(
            "You are the quality-assurance and compliance reviewer for Campus Helpdesk "
            "communications. You reject ungrounded claims, verify every citation matches "
            "the retrieved passages, and require staff approval whenever circulars conflict "
            "or evidence is missing."
        ),
        llm=llm or get_crewai_llm(),
        verbose=False,
        allow_delegation=False,
    )


def run_enquiry_intake(
    question: str,
    student_program: str = "General",
    llm: Any | None = None,
) -> EnquiryClassification:
    """Use the CrewAI Enquiry Agent to classify the query and generate RAG search queries."""
    enquiry_agent = build_enquiry_agent(llm=llm)
    task = Task(
        description=(
            "Analyze the following campus helpdesk question and prepare structured triage metadata "
            "for document retrieval.\n\n"
            f"STUDENT PROGRAM: {student_program}\n"
            f"QUESTION: {question}\n\n"
            "Return ONLY valid JSON matching:\n"
            "{\n"
            '  "category": "attendance|examinations|fees|library|mixed|out_of_scope",\n'
            '  "intent_summary": "short 1-sentence summary",\n'
            '  "search_queries": ["query 1", "query 2", "query 3"],\n'
            '  "is_exceptional_request": false,\n'
            '  "exceptional_indicators": ["e.g. medical condonation, fee waiver, borderline %"]\n'
            "}"
        ),
        expected_output="Valid JSON matching EnquiryClassification.",
        agent=enquiry_agent,
    )
    crew = Crew(
        agents=[enquiry_agent],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )
    result = crew.kickoff()
    parsed = _extract_json_block(str(result))
    classification = EnquiryClassification.model_validate(parsed)
    if not classification.search_queries:
        classification.search_queries = [question]
    elif question not in classification.search_queries:
        classification.search_queries.insert(0, question)
    return classification


def run_response_review_crew(
    question: str,
    requester_name: str,
    classification: EnquiryClassification,
    passages: list[RetrievedPassage],
    specialist: SpecialistAssessment,
    llm: Any | None = None,
) -> ReviewedResponse:
    """Collaborate between Enquiry Agent (drafter) and Response Reviewer Agent (auditor)."""
    enquiry_agent = build_enquiry_agent(llm=llm)
    reviewer_agent = build_response_reviewer_agent(llm=llm)

    passages_summary = "\n".join(
        f"- {p.citation} (score={p.relevance_score}, effective={p.effective_date}): {p.text}"
        for p in passages
    ) or "(No passages retrieved)"

    specialist_json = specialist.model_dump_json(indent=2, exclude={"raw_a2a_exchange"})

    draft_task = Task(
        description=(
            f"Draft a helpful, polite, accurate campus helpdesk reply addressed to {requester_name}.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"CLASSIFICATION:\n{classification.model_dump_json(indent=2)}\n\n"
            f"RETRIEVED PASSAGES:\n{passages_summary}\n\n"
            f"A2A POLICY SPECIALIST ASSESSMENT:\n{specialist_json}\n\n"
            "REQUIREMENTS:\n"
            "- Ground EVERY factual policy statement in the retrieved passages.\n"
            "- Include inline citations formatted exactly like [filename.pdf, p. X, Section Y.Z].\n"
            "- If the specialist flagged conflicting circulars, clearly explain BOTH rules with their "
            "citations and state that staff confirmation is required.\n"
            "- If evidence is missing, explicitly state that no campus policy document covers this "
            "request and that the enquiry is escalated to human staff.\n"
            "- Do NOT fabricate rules, numbers, or deadlines."
        ),
        expected_output="A grounded, well-structured draft email/helpdesk response with exact citations.",
        agent=enquiry_agent,
    )

    review_task = Task(
        description=(
            "Audit the Enquiry Agent's draft response against the retrieved passages and the A2A "
            "Policy Specialist assessment.\n\n"
            f"ORIGINAL QUESTION:\n{question}\n\n"
            f"RETRIEVED PASSAGES:\n{passages_summary}\n\n"
            f"A2A POLICY SPECIALIST ASSESSMENT:\n{specialist_json}\n\n"
            "CHECKLIST:\n"
            "1. Are all citations valid and present in the retrieved passages?\n"
            "2. Are any policy conflicts or missing evidence properly disclosed?\n"
            "3. Should human staff approval be required before sending?\n"
            "   (MUST be true if specialist.requires_human_approval is true, conflicts are unresolved, "
            "missing_evidence is true, or grounding cannot be verified.)\n\n"
            "Return ONLY valid JSON matching:\n"
            "{\n"
            '  "draft_response": "final audited response text ready for student or staff review",\n'
            '  "citations_used": ["[file.pdf, p. 1, Section 1.1]"],\n'
            '  "grounding_verified": true,\n'
            '  "reviewer_notes": "concise audit notes",\n'
            '  "recommend_human_approval": true,\n'
            '  "escalation_reasons": ["reason 1"]\n'
            "}"
        ),
        expected_output="Valid JSON matching ReviewedResponse.",
        agent=reviewer_agent,
        context=[draft_task],
    )

    crew = Crew(
        agents=[enquiry_agent, reviewer_agent],
        tasks=[draft_task, review_task],
        process=Process.sequential,
        verbose=False,
    )
    crew_result = crew.kickoff()
    parsed = _extract_json_block(str(crew_result))
    reviewed = ReviewedResponse.model_validate(parsed)

    # Enforce safety/compliance invariants from specialist assessment
    escalation_reasons = list(reviewed.escalation_reasons)
    recommend_human = reviewed.recommend_human_approval or specialist.requires_human_approval
    if specialist.escalation_reasons:
        for reason in specialist.escalation_reasons:
            if reason not in escalation_reasons:
                escalation_reasons.append(reason)
    if not reviewed.grounding_verified:
        recommend_human = True
        if "Response grounding verification failed" not in escalation_reasons:
            escalation_reasons.append("Response grounding verification failed")

    if not reviewed.citations_used and specialist.citations:
        reviewed.citations_used = list(specialist.citations)

    reviewed.recommend_human_approval = recommend_human
    reviewed.escalation_reasons = escalation_reasons
    return reviewed

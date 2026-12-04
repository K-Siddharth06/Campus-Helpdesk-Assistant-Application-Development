"""End-to-end automated tests for RAG, separate-process A2A, LangGraph HITL, FastAPI, and n8n workflow."""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.a2a_specialist.client import consult_policy_specialist_a2a  # noqa: E402
from src.api.app import create_api_app  # noqa: E402
from src.config import Settings  # noqa: E402
from src.models import (  # noqa: E402
    EnquiryClassification,
    EnquiryRequest,
    HumanDecisionRequest,
    PolicyConflict,
    RetrievedPassage,
    ReviewedResponse,
    SpecialistAssessment,
)
from src.rag.indexer import index_documents  # noqa: E402
from src.rag.retriever import CampusPolicyRetriever  # noqa: E402
from src.storage.ticket_store import SQLiteTicketStore  # noqa: E402
from src.workflow.graph import HelpdeskOrchestrator, build_helpdesk_graph  # noqa: E402


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight keyword-hash embeddings so RAG tests run deterministically offline."""

    KEYWORDS = [
        "attendance",
        "75",
        "80",
        "65",
        "70",
        "medical",
        "condonation",
        "laboratory",
        "hospitalization",
        "fee",
        "late",
        "500",
        "scholarship",
        "waiver",
        "reevaluation",
        "re-evaluation",
        "1000",
        "library",
        "book",
        "books",
        "postgraduate",
        "overdue",
        "fine",
        "exam",
        "hall",
        "ticket",
    ]

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [1.0 if kw in lower else 0.0 for kw in self.KEYWORDS]
        # Add deterministic hash tail to ensure non-zero norm
        digest = hashlib.sha256(lower.encode("utf-8")).digest()
        for b in digest[:8]:
            vec.append((b / 255.0) * 0.1)
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_rag_indexing_and_citations(tmp_path: Path) -> None:
    cfg = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_dir=str(PROJECT_ROOT / "data" / "documents"),
        rag_min_relevance=0.2,
        rag_top_k=5,
    )
    emb = DeterministicTestEmbeddings()
    count = index_documents(settings=cfg, embeddings=emb, force_rebuild=True)
    assert count >= 15

    retriever = CampusPolicyRetriever(settings=cfg, embeddings=emb)
    passages = retriever.retrieve(["postgraduate student library books overdue fine"])
    assert len(passages) >= 1
    assert any("library_rules_and_circulation_2026.pdf" == p.source_file for p in passages)
    assert all(p.page >= 1 and p.section for p in passages)
    assert any("[library_rules_and_circulation_2026.pdf, p." in p.citation for p in passages)


def test_rag_retrieves_conflicting_attendance_circulars(tmp_path: Path) -> None:
    cfg = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_dir=str(PROJECT_ROOT / "data" / "documents"),
        rag_min_relevance=0.2,
        rag_top_k=6,
    )
    emb = DeterministicTestEmbeddings()
    index_documents(settings=cfg, embeddings=emb, force_rebuild=True)
    retriever = CampusPolicyRetriever(settings=cfg, embeddings=emb)
    passages = retriever.retrieve(["medical condonation 65% 70% laboratory attendance 80%"])
    sources = {p.source_file for p in passages}
    assert "academic_attendance_handbook_2025.pdf" in sources
    assert "circular_2026_attendance_amendment.pdf" in sources


def test_real_a2a_separate_process_exchange() -> None:
    """Spawn the A2A Policy Specialist server in a real separate OS process and talk via a2a-sdk."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    helper_code = f"""
import uvicorn
from src.a2a_specialist.server import create_a2a_app
from src.config import Settings

# Monkeypatch CrewAI specialist call inside separate process so test runs deterministically without external LLM fees
import src.a2a_specialist.executor as ex_mod
from src.models import PolicyConflict, SpecialistAssessment

def deterministic_specialist(question, classification, passages, settings=None, llm=None):
    return SpecialistAssessment(
        summary="Detected conflict between 2025 Handbook (65% condonation) and Circular ACAD/2026/14 (70% floor).",
        applicable_rules=[
            "75% minimum attendance [academic_attendance_handbook_2025.pdf, p. 1, Section 1.1]",
            "80% lab attendance and 70% condonation floor [circular_2026_attendance_amendment.pdf, p. 1, Section 1.2]",
        ],
        conflicts=[
            PolicyConflict(
                conflict_id="CONF-1",
                topic="Medical condonation minimum floor",
                severity="high",
                source_a="[academic_attendance_handbook_2025.pdf, p. 2, Section 1.2]",
                rule_a="65%-74% eligible for medical condonation",
                source_b="[circular_2026_attendance_amendment.pdf, p. 1, Section 1.2]",
                rule_b="70% minimum required; below 70% detained; Senate clarification pending",
                resolution_status="unresolved",
                explanation="67% attendance is eligible under 2025 Handbook but barred under 2026 Circular pending Senate clarification.",
            )
        ],
        missing_evidence=False,
        is_exceptional_case=True,
        requires_human_approval=True,
        escalation_reasons=["Unresolved conflict between 2025 Handbook and Circular ACAD/2026/14"],
        confidence=0.92,
        citations=[p.citation for p in passages],
    )

ex_mod.analyze_with_policy_specialist = deterministic_specialist
app = create_a2a_app(Settings(a2a_specialist_url="{base_url}"))
uvicorn.run(app, host="127.0.0.1", port={port}, log_level="warning")
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", helper_code],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for A2A server health
        deadline = time.time() + 25
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    healthy = True
                    break
            except Exception:
                time.sleep(0.3)
        if not healthy:
            proc.terminate()
            out, err = proc.communicate(timeout=5)
            raise AssertionError(
                f"A2A server subprocess failed to start (rc={proc.returncode}).\n"
                f"STDOUT:\n{out.decode('utf-8', errors='replace')}\n"
                f"STDERR:\n{err.decode('utf-8', errors='replace')}"
            )

        card_resp = httpx.get(f"{base_url}/.well-known/agent-card.json", timeout=3.0)
        assert card_resp.status_code == 200
        assert card_resp.json()["name"] == "Campus Policy & Conflict Resolution Specialist"

        passages = [
            RetrievedPassage(
                chunk_id="c1",
                source_file="circular_2026_attendance_amendment.pdf",
                doc_id="ACAD/2026/14",
                doc_title="Circular ACAD/2026/14",
                effective_date="2026-08-01",
                page=1,
                section="Section 1.2 Revised Medical Condonation Floor (70%)",
                text="Medical condonation floor is 70%.",
                relevance_score=0.9,
            )
        ]
        assessment = consult_policy_specialist_a2a(
            question="I have 67% attendance due to hospitalization. Am I eligible for condonation?",
            classification={"category": "attendance", "is_exceptional_request": True},
            passages=passages,
            base_url_override=base_url,
        )
        assert assessment.a2a_task_id
        assert len(assessment.conflicts) == 1
        assert assessment.requires_human_approval is True
        assert assessment.raw_a2a_exchange["protocol"] == "A2A (JSON-RPC)"
        assert assessment.raw_a2a_exchange["response"]["events_count"] >= 1
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_langgraph_hitl_approval_and_rejection_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_dir=str(PROJECT_ROOT / "data" / "documents"),
        sqlite_db_path=str(tmp_path / "helpdesk.db"),
        n8n_log_dir=str(tmp_path / "n8n_logs"),
        n8n_approval_webhook_url="http://127.0.0.1:59999/webhook/campus-approval",
        rag_min_relevance=0.2,
    )
    emb = DeterministicTestEmbeddings()
    index_documents(settings=cfg, embeddings=emb, force_rebuild=True)

    n8n_calls: list[dict[str, Any]] = []

    def fake_intake(question: str, student_program: str = "General") -> EnquiryClassification:
        q_lower = question.lower()
        if "book" in q_lower or "library" in q_lower:
            return EnquiryClassification(
                category="library",
                intent_summary="Library borrowing and fine policy",
                search_queries=[question, "postgraduate library books overdue fine"],
                is_exceptional_request=False,
            )
        if "drone" in q_lower or "motorcycle" in q_lower:
            return EnquiryClassification(
                category="out_of_scope",
                intent_summary="Missing policy topic",
                search_queries=[question],
                is_exceptional_request=True,
                exceptional_indicators=["Uncovered policy"],
            )
        return EnquiryClassification(
            category="attendance",
            intent_summary="Medical condonation at 67% in lab course",
            search_queries=[question, "medical condonation 65% 70% attendance"],
            is_exceptional_request=True,
            exceptional_indicators=["Medical condonation"],
        )

    def fake_specialist(question: str, classification: dict[str, Any], passages: list[RetrievedPassage], settings=None) -> SpecialistAssessment:
        q_lower = question.lower()
        if "library" in q_lower or "book" in q_lower:
            return SpecialistAssessment(
                a2a_task_id="a2a-lib-1",
                summary="Clear library borrowing policy found.",
                applicable_rules=["PG students borrow 6 books for 21 days; overdue fine INR 5/day."],
                conflicts=[],
                missing_evidence=False,
                is_exceptional_case=False,
                requires_human_approval=False,
                confidence=0.95,
                citations=[p.citation for p in passages],
                raw_a2a_exchange={"protocol": "A2A (JSON-RPC)", "task_id": "a2a-lib-1"},
            )
        if "drone" in q_lower or "motorcycle" in q_lower:
            return SpecialistAssessment(
                a2a_task_id="a2a-miss-1",
                summary="No campus policy covers motorcycle parking refunds or overnight drone lab access.",
                conflicts=[],
                missing_evidence=True,
                missing_evidence_reason="Topic absent from corpus",
                is_exceptional_case=True,
                requires_human_approval=True,
                escalation_reasons=["Missing documentary evidence"],
                confidence=0.1,
                citations=[],
                raw_a2a_exchange={"protocol": "A2A (JSON-RPC)", "task_id": "a2a-miss-1"},
            )
        return SpecialistAssessment(
            a2a_task_id="a2a-att-1",
            summary="Conflict between 2025 Handbook (65% floor) and 2026 Circular (70% floor).",
            conflicts=[
                PolicyConflict(
                    conflict_id="CONF-ATT-1",
                    topic="Medical condonation threshold",
                    severity="high",
                    source_a="[academic_attendance_handbook_2025.pdf, p. 2, Section 1.2]",
                    rule_a="65%-74% medical condonation allowed",
                    source_b="[circular_2026_attendance_amendment.pdf, p. 1, Section 1.2]",
                    rule_b="70% minimum floor; Senate clarification pending",
                    resolution_status="unresolved",
                    explanation="Student has 67% which falls in conflicting band.",
                )
            ],
            missing_evidence=False,
            is_exceptional_case=True,
            requires_human_approval=True,
            escalation_reasons=["Conflicting circulars", "Exceptional medical condonation"],
            confidence=0.88,
            citations=[p.citation for p in passages],
            raw_a2a_exchange={"protocol": "A2A (JSON-RPC)", "task_id": "a2a-att-1"},
        )

    def fake_review(question, requester_name, classification, passages, specialist) -> ReviewedResponse:
        cits = specialist.citations or [p.citation for p in passages]
        if specialist.missing_evidence:
            draft = f"Dear {requester_name}, no campus policy document covers this request; escalated to staff."
        elif specialist.conflicts:
            draft = (
                f"Dear {requester_name}, there is a policy conflict between "
                f"{specialist.conflicts[0].source_a} and {specialist.conflicts[0].source_b}. "
                "Your case requires Academic Affairs approval."
            )
        else:
            draft = f"Dear {requester_name}, PG students may borrow 6 books for 21 days with INR 5/day fine {cits[0]}."
        return ReviewedResponse(
            draft_response=draft,
            citations_used=cits,
            grounding_verified=True,
            reviewer_notes="Verified citations and escalation policy.",
            recommend_human_approval=specialist.requires_human_approval,
            escalation_reasons=specialist.escalation_reasons,
        )

    graph = build_helpdesk_graph(
        intake_fn=fake_intake,
        retriever_factory=lambda: CampusPolicyRetriever(settings=cfg, embeddings=emb),
        specialist_fn=fake_specialist,
        review_fn=fake_review,
        settings=cfg,
    )
    store = SQLiteTicketStore(cfg.resolve_path(cfg.sqlite_db_path))
    orch = HelpdeskOrchestrator(settings=cfg, store=store, graph=graph)
    monkeypatch.setattr(orch, "_notify_n8n", lambda t: (n8n_calls.append({"ticket_id": t.ticket_id, "status": t.status}) or "http_200"))

    app = create_api_app(settings=cfg, orchestrator=orch)
    client = TestClient(app)

    # 1. Routine Library Query -> Auto Approved
    r_lib = client.post(
        "/api/v1/enquiries",
        json={
            "requester_name": "Riya",
            "requester_email": "riya@example.com",
            "question": "How many library books can a postgraduate student borrow and what is the overdue fine?",
        },
    )
    assert r_lib.status_code == 200
    t_lib = r_lib.json()
    assert t_lib["status"] == "APPROVED_AUTO"
    assert len(t_lib["citations"]) >= 1

    # 2. Conflicting Attendance Query -> Pending HITL -> Staff Approves
    r_att = client.post(
        "/api/v1/enquiries",
        json={
            "requester_name": "Aarav",
            "requester_email": "aarav@example.com",
            "question": "I have 67% attendance in a lab course due to hospitalization. Can I get medical condonation?",
        },
    )
    assert r_att.status_code == 200
    t_att = r_att.json()
    assert t_att["status"] == "PENDING_HUMAN_APPROVAL"
    assert len(t_att["conflicts"]) == 1

    r_app = client.post(
        f"/api/v1/tickets/{t_att['ticket_id']}/decision",
        json={
            "decision": "approve",
            "reviewer_name": "Dr. Meera Nair",
            "reviewer_notes": "Approved under pre-2025 transitional rule.",
            "edited_response": t_att["draft_response"] + " Approved by Dean.",
        },
    )
    assert r_app.status_code == 200
    approved = r_app.json()
    assert approved["status"] == "APPROVED_BY_STAFF"
    assert "Approved by Dean." in approved["final_response"]
    assert approved["n8n_callback_status"] == "http_200"

    # 3. Missing Evidence Query -> Pending HITL -> Staff Rejects
    r_miss = client.post(
        "/api/v1/enquiries",
        json={
            "requester_name": "Kabir",
            "requester_email": "kabir@example.com",
            "question": "Can I get a refund on my motorcycle parking permit and overnight drone lab access?",
        },
    )
    assert r_miss.status_code == 200
    t_miss = r_miss.json()
    assert t_miss["status"] == "PENDING_HUMAN_APPROVAL"
    assert t_miss["missing_evidence"] is True

    r_rej = client.post(
        f"/api/v1/tickets/{t_miss['ticket_id']}/decision",
        json={
            "decision": "reject",
            "reviewer_name": "Dr. Meera Nair",
            "reviewer_notes": "Outside campus helpdesk policy scope; redirected to Transport Office.",
        },
    )
    assert r_rej.status_code == 200
    rejected = r_rej.json()
    assert rejected["status"] == "REJECTED_BY_STAFF"
    assert rejected["final_response"] == ""
    assert len(n8n_calls) == 2

    # 4. Outcome logging endpoint (simulating n8n outcome logger)
    r_log = client.post(
        "/api/v1/outcomes/log",
        json={
            "ticket_id": approved["ticket_id"],
            "status": "APPROVED_BY_STAFF",
            "email_to": "aarav@example.com",
            "n8n_execution_id": "exec-42",
        },
    )
    assert r_log.status_code == 200
    assert Path(r_log.json()["log_file"]).exists()


def test_n8n_workflow_export_structure() -> None:
    wf_path = PROJECT_ROOT / "n8n" / "campus_helpdesk_workflow.json"
    assert wf_path.exists()
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    node_types = {n["type"] for n in wf["nodes"]}
    assert "n8n-nodes-base.webhook" in node_types
    assert "n8n-nodes-base.httpRequest" in node_types
    assert "n8n-nodes-base.wait" in node_types
    assert "n8n-nodes-base.if" in node_types
    assert "n8n-nodes-base.emailSend" in node_types
    assert "$env." not in wf_path.read_text(encoding="utf-8")


def test_extract_json_block_with_surrounding_braces() -> None:
    from src.utils import extract_json_block

    noisy = 'Note {ignore this} before JSON:\n{"status": "ok", "count": 2}\nTrailing {note}.'
    assert extract_json_block(noisy) == {"status": "ok", "count": 2}

"""Comprehensive automated test suite for CAMPUSOS – Intelligent Campus Operations."""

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
from langchain_core.embeddings import Embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from a2a_specialist.client import consult_policy_specialist  # noqa: E402
from config import Settings  # noqa: E402
from integrations.n8n_email import trigger_n8n_and_deliver  # noqa: E402
from langgraph_workflow.orchestrator import CampusWorkflowOrchestrator, build_campus_graph  # noqa: E402
from models import (  # noqa: E402
    ClaimVerification,
    ConflictClause,
    EnquiryAnalysisOutput,
    EnquirySubmission,
    HumanReviewDecision,
    RetrievedChunk,
    ReviewerDecision,
    SpecialistFindings,
)
from rag.pipeline import CampusRAGPipeline  # noqa: E402
from storage.db import CampusDB  # noqa: E402
from utils import extract_json_block  # noqa: E402


class DeterministicEmbeddings(Embeddings):
    KEYWORDS = [
        "attendance", "72", "75", "80", "65", "74", "medical", "condonation",
        "hospitalization", "exam", "exams", "debarred", "fee", "fees", "late",
        "500", "scholarship", "waiver", "re-evaluation", "1000", "library",
        "book", "books", "postgraduate", "overdue", "fine", "21", "days",
    ]

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        v = [1.0 if kw in low else 0.0 for kw in self.KEYWORDS]
        digest = hashlib.sha256(low.encode("utf-8")).digest()
        for b in digest[:8]:
            v.append((b / 255.0) * 0.1)
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_rag_dual_gate_and_kb_manifest(tmp_path: Path) -> None:
    cfg = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        kb_manifest_path=str(tmp_path / "kb_manifest.json"),
        documents_dir=str(PROJECT_ROOT / "data" / "documents"),
        rag_min_relevance=0.25,
        rag_min_keyword_coverage=0.15,
    )
    rag = CampusRAGPipeline(settings=cfg, embeddings=DeterministicEmbeddings())
    manifest = rag.list_documents_manifest()
    assert manifest["total_documents"] == 5
    assert "Attendance_Policy_2025.pdf" in manifest["documents"]
    assert "Attendance_Policy_2026.pdf" in manifest["documents"]

    # Conflict query retrieves both 2025 and 2026 attendance policies
    chunks, metrics = rag.retrieve("I have 72% attendance due to hospitalization. Can I write my exams?")
    assert metrics["evidence_sufficient"] is True
    files = {c.filename for c in chunks}
    assert "Attendance_Policy_2025.pdf" in files
    assert "Attendance_Policy_2026.pdf" in files

    # Out-of-scope query fails dual gate (keyword coverage / relevance)
    _, oos_metrics = rag.retrieve("Can I get a refund on my motorcycle parking permit and drone lab?")
    assert oos_metrics["evidence_sufficient"] is False


def test_real_a2a_separate_process_port_8100(tmp_path: Path) -> None:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    helper = f"""
import uvicorn
import a2a_specialist.executor as ex_mod
from a2a_specialist.server import create_a2a_app
from config import Settings
from models import ConflictClause, SpecialistFindings

def fake_analyze(question, category, chunks, draft_answer="", settings=None, llm=None):
    return SpecialistFindings(
        a2a_status="OK",
        summary="2025 (65%-74% condonation) conflicts with 2026 (<75% debarred).",
        applicable_clauses=["[Source: Attendance_Policy_2025.pdf, Page 2, Section 1.2]"],
        conflicts_detected=True,
        conflict_clauses=[
            ConflictClause(
                conflict_id="CONF-ATT-1",
                topic="72% Attendance Condonation vs Debarment",
                severity="high",
                doc_a="Attendance_Policy_2025.pdf",
                doc_a_version="2025.1",
                doc_a_effective_date="2025-07-01",
                clause_a="65%-74% eligible for medical condonation",
                doc_b="Attendance_Policy_2026.pdf",
                doc_b_version="2026.1",
                doc_b_effective_date="2026-08-01",
                clause_b="Below 75% strictly debarred",
                authoritative_status="UNRESOLVED_CONFLICT",
                explanation="Transitional cohort rule requires staff determination.",
            )
        ],
        requires_escalation=True,
        escalation_reasons=["Unresolved policy conflict"],
        citations=[c.citation for c in chunks],
        confidence=0.91,
    )

ex_mod.analyze_policy_evidence = fake_analyze
app = create_a2a_app(Settings(a2a_specialist_url="{base_url}", a2a_specialist_port={port}))
uvicorn.run(app, host="127.0.0.1", port={port}, log_level="warning")
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", helper],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.time() + 25
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    healthy = True
                    break
            except Exception:
                time.sleep(0.3)
        assert healthy, "A2A subprocess failed to start"

        card = httpx.get(f"{base_url}/.well-known/agent-card.json", timeout=3.0).json()
        assert card["name"] == "Campus Helpdesk Policy Specialist Agent"

        cfg = Settings(a2a_log_path=str(tmp_path / "a2a.jsonl"))
        findings, _ = consult_policy_specialist(
            enquiry_id="ENQ-TEST-1",
            question="I have 72% attendance. Can I write my exams?",
            category="Attendance",
            chunks=[
                RetrievedChunk(
                    chunk_id="c1",
                    filename="Attendance_Policy_2025.pdf",
                    version="2025.1",
                    page_number=2,
                    section_heading="Section 1.2",
                    publication_date="2025-06-15",
                    effective_date="2025-07-01",
                    text="65%-74% medical condonation allowed.",
                    similarity=0.88,
                    keyword_coverage=0.5,
                )
            ],
            settings=cfg,
            base_url_override=base_url,
        )
        assert findings.a2a_status == "OK"
        assert findings.a2a_task_id
        assert findings.conflicts_detected is True
        assert (tmp_path / "a2a.jsonl").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_11_step_workflow_sqlitesaver_revision_hitl_and_idempotency(tmp_path: Path) -> None:
    cfg = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        kb_manifest_path=str(tmp_path / "kb_manifest.json"),
        documents_dir=str(PROJECT_ROOT / "data" / "documents"),
        campusos_db_path=str(tmp_path / "campusos.db"),
        langgraph_checkpoints_db_path=str(tmp_path / "langgraph_checkpoints.db"),
        rag_min_relevance=0.25,
        rag_min_keyword_coverage=0.15,
        max_revision_cycles=2,
        imap_user="",
        imap_password="",
    )
    db = CampusDB(cfg.resolve_path(cfg.campusos_db_path))
    rag = CampusRAGPipeline(settings=cfg, embeddings=DeterministicEmbeddings())

    analyst_calls = {"count": 0}
    deliveries_called: list[str] = []

    def fake_analyst(**kwargs):
        analyst_calls["count"] += 1
        rev_notes = kwargs.get("revision_instructions", "")
        cits = [c.citation for c in kwargs["chunks"]]
        text = f"Draft v{analyst_calls['count']} with {cits[0] if cits else 'no citations'}."
        if rev_notes:
            text += f" Addressed: {rev_notes}"
        return (
            EnquiryAnalysisOutput(
                draft_answer=text,
                citations=cits,
                key_points=["Key point 1"],
                specialist_handoff_notes="Check 2025 vs 2026.",
                confidence=0.86,
            ),
            42,
        )

    def fake_specialist(**kwargs):
        return (
            SpecialistFindings(
                a2a_task_id="a2a-task-72",
                a2a_status="OK",
                summary="Conflict detected.",
                conflicts_detected=True,
                conflict_clauses=[
                    ConflictClause(
                        conflict_id="CONF-1",
                        topic="72% attendance",
                        doc_a="Attendance_Policy_2025.pdf",
                        clause_a="65%-74% condonation",
                        doc_b="Attendance_Policy_2026.pdf",
                        clause_b="<75% debarred",
                        explanation="Borderline case.",
                    )
                ],
                requires_escalation=True,
                escalation_reasons=["Policy conflict"],
                citations=[c.citation for c in kwargs["chunks"]],
            ),
            35,
        )

    def fake_reviewer(**kwargs):
        # First pass requests revision; second pass escalates to human!
        if kwargs["revision_count"] == 0:
            return (
                ReviewerDecision(
                    decision="REQUEST_REVISION",
                    claim_verifications=[ClaimVerification(claim="Initial claim", status="PARTIAL")],
                    verified_citations=[c.citation for c in kwargs["chunks"]],
                    factual_confidence=0.65,
                    revision_instructions="Clarify both 2025 and 2026 clauses.",
                    reviewer_summary="Needs clarification.",
                ),
                30,
            )
        return (
            ReviewerDecision(
                decision="ESCALATE_TO_HUMAN",
                claim_verifications=[ClaimVerification(claim="72% falls in conflict band", status="SUPPORTED", citation="[Source: Attendance_Policy_2025.pdf, Page 2, Section 1.2]")],
                verified_citations=[c.citation for c in kwargs["chunks"]],
                factual_confidence=0.92,
                escalation_reasons=["Unresolved circular conflict"],
                reviewer_summary="Ready for Approval Desk.",
            ),
            28,
        )

    def fake_revalidate(**kwargs):
        return (
            ReviewerDecision(
                decision="APPROVE_FOR_HUMAN_REVIEW",
                claim_verifications=[ClaimVerification(claim="Edited claim", status="SUPPORTED")],
                verified_citations=[c.citation for c in kwargs["chunks"]],
                factual_confidence=0.95,
                reviewer_summary="Edited text revalidated.",
            ),
            15,
        )

    def fake_deliver(state, db_inst, settings_inst):
        deliveries_called.append(state["enquiry_id"])
        return {
            "smtp_status": "SENT",
            "verification_status": "Delivery sent – receipt not verified",
            "n8n_execution_id": "exec-1",
            "message_id": "<msg-1@test>",
        }

    def make_orch():
        g = build_campus_graph(
            db=db,
            rag_pipeline=rag,
            settings=cfg,
            analyst_fn=fake_analyst,
            specialist_fn=fake_specialist,
            reviewer_fn=fake_reviewer,
            revalidate_fn=fake_revalidate,
            deliver_fn=fake_deliver,
        )
        return CampusWorkflowOrchestrator(settings=cfg, db=db, rag_pipeline=rag, graph=g)

    orch1 = make_orch()
    sub = EnquirySubmission(
        enquiry_id="ENQ-HITL-01",
        requester_name="Aarav",
        requester_email="aarav@test.edu",
        question="I have 72% attendance due to hospitalization. Can I write my exams?",
    )
    paused = orch1.submit_enquiry(sub)
    assert paused["status"] == "PENDING_HUMAN_APPROVAL"
    assert analyst_calls["count"] == 2  # initial + 1 REQUEST_REVISION loop!
    assert len(db.get_replay_steps("ENQ-HITL-01")) >= 6
    assert len(db.list_flight_records("ENQ-HITL-01")) >= 3

    # Simulate full app restart by creating brand-new orchestrator reading from langgraph_checkpoints.db!
    orch2 = make_orch()
    # Test EDITED -> revalidate_edited_response -> finalise_response -> trigger_n8n
    resumed = orch2.submit_human_decision(
        "ENQ-HITL-01",
        HumanReviewDecision(
            action="EDITED",
            reviewer_name="Dean",
            reviewer_notes="Approved with transitional guidance.",
            edited_response="Approved with transitional condonation [Source: Attendance_Policy_2025.pdf, Page 2, Section 1.2].",
        ),
    )
    assert resumed["approval_status"] == "EDITED"
    assert deliveries_called == ["ENQ-HITL-01"]

    # Test REJECTED -> NOT_SENT_REJECTED (zero email sent)
    sub_rej = EnquirySubmission(
        enquiry_id="ENQ-REJ-01",
        requester_name="Kabir",
        requester_email="kabir@test.edu",
        question="Can I get a refund on my motorcycle parking permit?",
    )
    orch2.submit_enquiry(sub_rej)
    assert len(db.list_unanswered()) >= 1
    rej_res = orch2.submit_human_decision(
        "ENQ-REJ-01",
        HumanReviewDecision(action="REJECTED", reviewer_name="Staff", reviewer_notes="Out of scope"),
    )
    assert rej_res["approval_status"] == "REJECTED"
    assert rej_res["delivery_result"]["smtp_status"] == "NOT_SENT_REJECTED"
    assert deliveries_called == ["ENQ-HITL-01"]  # still only the approved one!


def test_idempotency_blocks_duplicate_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        campusos_db_path=str(tmp_path / "campusos.db"),
        n8n_log_dir=str(tmp_path / "n8n_logs"),
        n8n_webhook_url="http://127.0.0.1:59999/webhook/campusos-deliver",
        imap_user="",
        imap_password="",
    )
    db = CampusDB(cfg.resolve_path(cfg.campusos_db_path))
    http_calls = {"count": 0}

    class FakeResp:
        status_code = 200
        headers = {"content-type": "application/json"}

        def raise_for_status(self):
            return None

        def json(self):
            return {"execution_id": "exec-99", "message_id": "<id-99@test>", "smtp_status": "SENT"}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def post(self, *a, **kw):
            http_calls["count"] += 1
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    state = {
        "enquiry_id": "ENQ-IDEM-1",
        "requester_name": "Riya",
        "requester_email": "riya@test.edu",
        "approval_status": "APPROVED",
        "final_response": "PG students may borrow 6 books.",
    }
    first = trigger_n8n_and_deliver(state, db, cfg, verify_wait_seconds=1)
    second = trigger_n8n_and_deliver(state, db, cfg, verify_wait_seconds=1)
    assert first["skipped_duplicate"] is False
    assert second["skipped_duplicate"] is True
    assert http_calls["count"] == 1


def test_n8n_workflow_and_json_extractor() -> None:
    wf_path = PROJECT_ROOT / "n8n" / "campus_helpdesk_workflow.json"
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    names = {n["name"] for n in wf["nodes"]}
    assert "IF Human Approval Verified" in names
    assert "Send Email: SMTP Delivery" in names
    assert "Respond: Execution & Message ID" in names
    assert "$env." not in wf_path.read_text(encoding="utf-8")

    assert extract_json_block('Prose {ignore} -> {"ok": true}') == {"ok": True}

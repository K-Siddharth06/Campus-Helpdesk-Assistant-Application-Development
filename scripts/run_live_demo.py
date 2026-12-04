"""Run a live end-to-end CAMPUSOS demo with real Gemini LLM, all-MiniLM-L6-v2 RAG,
separate-process A2A Policy Specialist (:8100), SqliteSaver HITL, and evidence capture.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings  # noqa: E402
from langgraph_workflow.orchestrator import CampusWorkflowOrchestrator  # noqa: E402
from models import EnquirySubmission, HumanReviewDecision  # noqa: E402


def wait_for_health(url: str, timeout: int = 35) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Service at {url} did not become healthy within {timeout}s")


def main() -> None:
    settings = get_settings()
    a2a_url = settings.a2a_specialist_url.rstrip("/")
    evidence_dir = PROJECT_ROOT / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    a2a_proc = subprocess.Popen(
        [sys.executable, "-m", "a2a_specialist.server"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_health(f"{a2a_url}/health", timeout=40)
        print("A2A Policy Specialist (:8100) is healthy.", flush=True)

        orch = CampusWorkflowOrchestrator(settings=settings)
        orch.rag.rebuild_index()

        # Scenario 1: Conflicting Attendance Policies (72% exam eligibility) -> APPROVED
        s1 = orch.submit_enquiry(
            EnquirySubmission(
                requester_name="Aarav Sharma",
                requester_email=settings.test_inbox_email or "aarav.sharma@example.edu",
                student_program="B.Tech (UG)",
                question="I have 72% attendance due to hospitalization. Can I write my end-semester exams?",
                is_demo=True,
                source_channel="live_demo",
            )
        )
        print(
            f"[Scenario 1 - 72% Attendance] id={s1['enquiry_id']}, status={s1['status']}, "
            f"conflicts={s1.get('conflicts_detected')}, a2a={s1.get('a2a_status')}",
            flush=True,
        )
        s1_final = orch.submit_human_decision(
            s1["enquiry_id"],
            HumanReviewDecision(
                action="APPROVED",
                reviewer_name="Dr. Meera Nair (Academic Affairs)",
                reviewer_notes="Verified medical certificate; approved transitional condonation review.",
                edited_response=s1.get("draft_answer", ""),
            ),
        )
        print(f"[Scenario 1 - Human Decision] status={s1_final['status']}, approval={s1_final['approval_status']}", flush=True)

        # Scenario 2: Library Rules -> EDITED & REVALIDATED
        s2 = orch.submit_enquiry(
            EnquirySubmission(
                requester_name="Riya Verma",
                requester_email=settings.test_inbox_email or "riya.verma@example.edu",
                student_program="M.Tech (PG)",
                question="How many books can a postgraduate student borrow from the library, for how many days, and what is the overdue fine per day?",
                is_demo=True,
                source_channel="live_demo",
            )
        )
        print(f"[Scenario 2 - Library] id={s2['enquiry_id']}, status={s2['status']}, citations={len(s2.get('citations', []))}", flush=True)
        edited_lib = (
            s2.get("draft_answer", "")
            + "\n\nNote: Remote IEEE/Springer access is also available 24/7 via SSO "
            "[Source: Library_Circulation_Rules_2026.pdf, Page 2, Section 4.2 Overdue Fines, Lost Books & Digital Library]."
        )
        s2_final = orch.submit_human_decision(
            s2["enquiry_id"],
            HumanReviewDecision(
                action="EDITED",
                reviewer_name="Chief Librarian",
                reviewer_notes="Added remote digital library note and revalidated.",
                edited_response=edited_lib,
            ),
        )
        print(f"[Scenario 2 - Human Decision] status={s2_final['status']}, approval={s2_final['approval_status']}", flush=True)

        # Scenario 3: Missing Evidence -> REJECTED (NOT_SENT_REJECTED)
        s3 = orch.submit_enquiry(
            EnquirySubmission(
                requester_name="Kabir Mehta",
                requester_email=settings.test_inbox_email or "kabir.mehta@example.edu",
                student_program="B.Tech (UG)",
                question="Can I get a refund on my campus motorcycle parking permit and overnight drone lab access?",
                is_demo=True,
                source_channel="live_demo",
            )
        )
        print(f"[Scenario 3 - Missing Evidence] id={s3['enquiry_id']}, sufficient={s3.get('evidence_sufficient')}", flush=True)
        s3_final = orch.submit_human_decision(
            s3["enquiry_id"],
            HumanReviewDecision(
                action="REJECTED",
                reviewer_name="Dr. Meera Nair (Academic Affairs)",
                reviewer_notes="Out of policy scope; redirected to Campus Security & Drone Lab Coordinator.",
            ),
        )
        print(f"[Scenario 3 - Human Decision] status={s3_final['status']}, delivery={s3_final.get('delivery_result', {}).get('smtp_status')}", flush=True)

        replay_1 = orch.db.get_replay_steps(s1["enquiry_id"])
        flights = orch.db.list_flight_records(limit=10)
        a2a_logs = orch.db.list_a2a_logs(limit=10)
        vault = orch.db.list_unanswered(limit=10)
        ledger = orch.db.list_audit_ledger(limit=20)

        (evidence_dir / "rag_and_a2a_sample.json").write_text(
            json.dumps(
                {
                    "attendance_conflict_case": s1_final,
                    "library_edited_case": s2_final,
                    "missing_evidence_rejected_case": s3_final,
                    "decision_replay_steps": replay_1,
                    "a2a_communication_logs": a2a_logs,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        (evidence_dir / "hitl_decisions.json").write_text(
            json.dumps(
                {
                    "approved_case": {
                        "enquiry_id": s1_final["enquiry_id"],
                        "approval_status": s1_final.get("approval_status"),
                        "conflict_clauses": s1_final.get("conflict_clauses"),
                        "citations": s1_final.get("citations"),
                    },
                    "edited_revalidated_case": {
                        "enquiry_id": s2_final["enquiry_id"],
                        "approval_status": s2_final.get("approval_status"),
                        "claim_verifications": s2_final.get("claim_verifications"),
                    },
                    "rejected_case": {
                        "enquiry_id": s3_final["enquiry_id"],
                        "approval_status": s3_final.get("approval_status"),
                        "delivery_result": s3_final.get("delivery_result"),
                    },
                    "unanswered_vault": vault,
                    "flight_recorder_sample": flights[:4],
                    "audit_ledger_sample": ledger[:10],
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        print("Saved CAMPUSOS evidence artifacts to evidence/", flush=True)
    finally:
        a2a_proc.terminate()
        a2a_proc.wait(timeout=5)


if __name__ == "__main__":
    main()

"""Run a live end-to-end demonstration against real Gemini LLM, ChromaDB RAG,
separate-process A2A Policy Specialist server, FastAPI backend, and HITL approval/rejection.

Saves sanitized evidence JSON artifacts to evidence/.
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

from src.config import get_settings  # noqa: E402


def wait_for_health(url: str, timeout: int = 30) -> None:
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


def _post_json(client: httpx.Client, url: str, payload: dict) -> dict:
    resp = client.post(url, json=payload)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text}")
    return resp.json()


def main() -> None:
    settings = get_settings()
    a2a_url = settings.a2a_specialist_url.rstrip("/")
    api_url = f"http://{settings.api_host}:{settings.api_port}".rstrip("/")
    evidence_dir = PROJECT_ROOT / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    a2a_proc = subprocess.Popen(
        [sys.executable, "-m", "src.a2a_specialist.server"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "src.api.app"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_health(f"{a2a_url}/health", timeout=40)
        wait_for_health(f"{api_url}/health", timeout=40)
        print("Both A2A Specialist (:8001) and FastAPI Backend (:8000) are healthy.")

        with httpx.Client(timeout=180.0) as client:
            # 1. Routine Library Query (expected auto-approve)
            t_lib = _post_json(
                client,
                f"{api_url}/api/v1/enquiries",
                {
                    "requester_name": "Riya Verma",
                    "requester_email": settings.test_inbox_email or "riya.verma@example.edu",
                    "student_program": "M.Tech (PG)",
                    "question": "How many books can a postgraduate student borrow from the library, for how many days, and what is the overdue fine per day?",
                    "source_channel": "live_demo",
                },
            )
            print(f"[Scenario 1 - Library] status={t_lib['status']}, citations={t_lib['citations']}", flush=True)

            # 2. Conflicting Attendance Circulars (expected PENDING_HUMAN_APPROVAL -> Staff Approve)
            t_att = _post_json(
                client,
                f"{api_url}/api/v1/enquiries",
                {
                    "requester_name": "Aarav Sharma",
                    "requester_email": settings.test_inbox_email or "aarav.sharma@example.edu",
                    "student_program": "B.Tech (UG)",
                    "question": "I am an undergraduate student in a laboratory-intensive course and my attendance is 67% due to hospitalization. Can I get medical condonation to write the end-semester exam?",
                    "source_channel": "live_demo",
                },
            )
            print(
                f"[Scenario 2 - Attendance Conflict] status={t_att['status']}, "
                f"conflicts={len(t_att['conflicts'])}, a2a_task={t_att['specialist_assessment'].get('a2a_task_id')}",
                flush=True,
            )

            # Staff approves Scenario 2
            t_att_dec = t_att
            if t_att["status"] == "PENDING_HUMAN_APPROVAL":
                t_att_dec = _post_json(
                    client,
                    f"{api_url}/api/v1/tickets/{t_att['ticket_id']}/decision",
                    {
                        "decision": "approve",
                        "reviewer_name": "Dr. Meera Nair (Academic Affairs)",
                        "reviewer_notes": "Verified hospital discharge summary; approved under transitional Academic Senate review.",
                        "edited_response": t_att["draft_response"],
                    },
                )
                print(f"[Scenario 2 - Staff Decision] status={t_att_dec['status']}", flush=True)

            # 3. Missing Evidence Query (expected PENDING_HUMAN_APPROVAL -> Staff Reject)
            t_miss = _post_json(
                client,
                f"{api_url}/api/v1/enquiries",
                {
                    "requester_name": "Kabir Mehta",
                    "requester_email": settings.test_inbox_email or "kabir.mehta@example.edu",
                    "student_program": "B.Tech (UG)",
                    "question": "Can I get a refund on my campus motorcycle parking permit and request overnight drone lab access?",
                    "source_channel": "live_demo",
                },
            )
            print(
                f"[Scenario 3 - Missing Evidence] status={t_miss['status']}, "
                f"missing_evidence={t_miss['missing_evidence']}",
                flush=True,
            )

            t_miss_dec = t_miss
            if t_miss["status"] == "PENDING_HUMAN_APPROVAL":
                t_miss_dec = _post_json(
                    client,
                    f"{api_url}/api/v1/tickets/{t_miss['ticket_id']}/decision",
                    {
                        "decision": "reject",
                        "reviewer_name": "Dr. Meera Nair (Academic Affairs)",
                        "reviewer_notes": "Outside Academic/Library/Finance policy scope; student advised to contact Campus Security & Drone Lab Coordinator.",
                    },
                )
                print(f"[Scenario 3 - Staff Decision] status={t_miss_dec['status']}", flush=True)

            # Fetch audit logs
            audit = client.get(f"{api_url}/api/v1/audit-logs").json()

        (evidence_dir / "rag_and_a2a_sample.json").write_text(
            json.dumps(
                {
                    "routine_library_ticket": t_lib,
                    "conflicting_attendance_ticket": t_att_dec,
                    "missing_evidence_ticket": t_miss_dec,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (evidence_dir / "hitl_decisions.json").write_text(
            json.dumps(
                {
                    "approved_ticket": {
                        "ticket_id": t_att_dec["ticket_id"],
                        "status": t_att_dec["status"],
                        "human_decision": t_att_dec["human_decision"],
                        "human_reviewer": t_att_dec["human_reviewer"],
                        "human_decision_notes": t_att_dec["human_decision_notes"],
                        "conflicts": t_att_dec["conflicts"],
                        "citations": t_att_dec["citations"],
                    },
                    "rejected_ticket": {
                        "ticket_id": t_miss_dec["ticket_id"],
                        "status": t_miss_dec["status"],
                        "human_decision": t_miss_dec["human_decision"],
                        "human_reviewer": t_miss_dec["human_reviewer"],
                        "human_decision_notes": t_miss_dec["human_decision_notes"],
                        "missing_evidence": t_miss_dec["missing_evidence"],
                    },
                    "recent_audit_logs": audit[:12],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("Saved live evidence to evidence/rag_and_a2a_sample.json and evidence/hitl_decisions.json")
    finally:
        api_proc.terminate()
        a2a_proc.terminate()
        api_proc.wait(timeout=5)
        a2a_proc.wait(timeout=5)


if __name__ == "__main__":
    main()

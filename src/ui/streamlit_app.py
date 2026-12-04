"""Streamlit GUI for Campus Helpdesk Enquiry Submission & Staff HITL Review."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402

settings = get_settings()
API_BASE = os.environ.get(
    "HELPDESK_API_URL",
    f"http://{settings.api_host}:{settings.api_port}",
).rstrip("/")
N8N_WEBHOOK_URL = settings.n8n_enquiry_webhook_url

st.set_page_config(
    page_title="Campus Helpdesk Assistant",
    page_icon="🎓",
    layout="wide",
)

st.title("Campus Helpdesk Assistant")
st.caption(
    "CrewAI (Enquiry, Policy Specialist, Response Reviewer) • LangGraph • RAG • "
    "A2A Protocol • Human-in-the-Loop • n8n Email Delivery"
)

with st.sidebar:
    st.subheader("System Status")
    try:
        health = httpx.get(f"{API_BASE}/health", timeout=3.0).json()
        st.success(f"Backend API: {health.get('status', 'ok')}")
        a2a_ok = health.get("a2a_specialist_status") == "ok"
        if a2a_ok:
            st.success(f"A2A Specialist: ok ({health.get('a2a_specialist_url')})")
        else:
            st.error("A2A Specialist: unreachable")
    except Exception as exc:
        st.error(f"Backend API offline ({exc})")

    if st.button("Rebuild RAG Index"):
        try:
            res = httpx.post(f"{API_BASE}/api/v1/rag/reindex", timeout=60.0)
            res.raise_for_status()
            st.info(f"Reindexed {res.json().get('reindexed_chunks')} chunks.")
        except Exception as exc:
            st.error(f"Reindex failed: {exc}")

tab_submit, tab_review, tab_history = st.tabs(
    ["1. Submit Enquiry", "2. Staff HITL Review Queue", "3. Ticket History & Audit Log"]
)

PRESET_QUESTIONS = {
    "Library (Routine / Clear)": (
        "How many books can a postgraduate student borrow from the library, "
        "for how many days, and what is the overdue fine per day?"
    ),
    "Attendance Condonation (Conflicting Circulars)": (
        "I am an undergraduate student in a laboratory-intensive course and my attendance "
        "is 67% due to hospitalization. Can I get medical condonation to write the end-semester exam?"
    ),
    "Fees & Re-evaluation (Conflicting Circulars)": (
        "My state scholarship disbursement is delayed—do I have to pay the INR 500/week late tuition fee? "
        "Also, what is the current answer-script re-evaluation fee per paper?"
    ),
    "Missing Evidence (Escalation)": (
        "Can I get a refund on my campus motorcycle parking permit and request overnight drone lab access?"
    ),
}

with tab_submit:
    st.subheader("Submit a Campus Enquiry")
    preset_choice = st.selectbox("Load sample scenario (optional)", ["Custom"] + list(PRESET_QUESTIONS.keys()))
    default_q = PRESET_QUESTIONS.get(preset_choice, "")

    with st.form("enquiry_form"):
        col1, col2 = st.columns(2)
        requester_name = col1.text_input("Requester Name", value="Aarav Sharma")
        requester_email = col2.text_input(
            "Requester Email (Test Inbox)",
            value=settings.test_inbox_email or "student@example.edu",
        )
        student_program = st.selectbox("Program", ["B.Tech (UG)", "M.Tech (PG)", "PhD", "General"])
        question = st.text_area("Enquiry Question", value=default_q, height=110)
        trigger_mode = st.radio(
            "Trigger Channel",
            ["Direct FastAPI Backend", "n8n Inbound Webhook"],
            horizontal=True,
        )
        submitted = st.form_submit_button("Submit Enquiry")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            payload = {
                "requester_name": requester_name,
                "requester_email": requester_email,
                "student_program": student_program,
                "question": question.strip(),
                "source_channel": "n8n" if trigger_mode == "n8n Inbound Webhook" else "streamlit",
            }
            target = N8N_WEBHOOK_URL if trigger_mode == "n8n Inbound Webhook" else f"{API_BASE}/api/v1/enquiries"
            with st.spinner("Running Enquiry Agent -> RAG -> A2A Policy Specialist -> Response Reviewer..."):
                try:
                    resp = httpx.post(target, json=payload, timeout=120.0)
                    resp.raise_for_status()
                    st.success(f"Submitted via {trigger_mode}!")
                    try:
                        st.json(resp.json())
                    except ValueError:
                        st.write(resp.text)
                except Exception as exc:
                    st.error(f"Submission failed: {exc}")

with tab_review:
    st.subheader("Pending Human-in-the-Loop Approvals")
    if st.button("Refresh Pending Queue"):
        st.rerun()

    try:
        pending_resp = httpx.get(
            f"{API_BASE}/api/v1/tickets",
            params={"status": "PENDING_HUMAN_APPROVAL"},
            timeout=10.0,
        )
        pending_resp.raise_for_status()
        pending = pending_resp.json()
    except Exception as exc:
        st.error(f"Could not load tickets: {exc}")
        pending = []

    if not pending:
        st.info("No tickets are currently waiting for staff approval.")
    else:
        for t in pending:
            with st.expander(
                f"Ticket {t['ticket_id']} | {t['requester_name']} | Category: {t.get('category', 'unknown')}",
                expanded=True,
            ):
                st.markdown(f"**Question:** {t['question']}")
                st.markdown(f"**Escalation Reasons:** {', '.join(t.get('escalation_reasons', []))}")
                if t.get("missing_evidence"):
                    st.warning("Flagged: Missing documentary evidence in corpus.")

                conflicts = t.get("conflicts", [])
                if conflicts:
                    st.error(f"Detected {len(conflicts)} Conflicting Circular(s)")
                    for c in conflicts:
                        st.markdown(
                            f"- **{c.get('conflict_id')} ({c.get('topic')})** [{c.get('severity')}]:\n"
                            f"  - Rule A ({c.get('source_a')}): {c.get('rule_a')}\n"
                            f"  - Rule B ({c.get('source_b')}): {c.get('rule_b')}\n"
                            f"  - Explanation: {c.get('explanation')}"
                        )

                st.markdown("**Citations:** " + (", ".join(t.get("citations", [])) or "None"))
                with st.expander("Retrieved RAG Passages & A2A Protocol Exchange"):
                    st.markdown("##### Retrieved Passages")
                    st.json(t.get("retrieved_passages", []))
                    st.markdown("##### A2A Exchange")
                    st.json(t.get("a2a_exchange", {}))

                edited_text = st.text_area(
                    "Draft Response (editable by staff before approval)",
                    value=t.get("draft_response", ""),
                    height=180,
                    key=f"draft_{t['ticket_id']}",
                )
                col_a, col_b = st.columns(2)
                reviewer_name = col_a.text_input(
                    "Staff Reviewer Name",
                    value="Dr. Meera Nair (Academic Affairs)",
                    key=f"rev_{t['ticket_id']}",
                )
                reviewer_notes = col_b.text_input(
                    "Decision Notes",
                    value="Verified circulars and confirmed policy guidance.",
                    key=f"notes_{t['ticket_id']}",
                )

                btn_col1, btn_col2 = st.columns(2)
                if btn_col1.button("Approve & Trigger n8n Email", key=f"approve_{t['ticket_id']}", type="primary"):
                    try:
                        res = httpx.post(
                            f"{API_BASE}/api/v1/tickets/{t['ticket_id']}/decision",
                            json={
                                "decision": "approve",
                                "reviewer_name": reviewer_name,
                                "reviewer_notes": reviewer_notes,
                                "edited_response": edited_text,
                            },
                            timeout=30.0,
                        )
                        res.raise_for_status()
                        st.success(f"Approved {t['ticket_id']}! n8n callback: {res.json().get('n8n_callback_status')}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Approval request failed: {exc}")

                if btn_col2.button("Reject Ticket", key=f"reject_{t['ticket_id']}"):
                    try:
                        res = httpx.post(
                            f"{API_BASE}/api/v1/tickets/{t['ticket_id']}/decision",
                            json={
                                "decision": "reject",
                                "reviewer_name": reviewer_name,
                                "reviewer_notes": reviewer_notes,
                            },
                            timeout=30.0,
                        )
                        res.raise_for_status()
                        st.warning(f"Rejected {t['ticket_id']}. n8n callback: {res.json().get('n8n_callback_status')}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Rejection request failed: {exc}")

with tab_history:
    st.subheader("All Tickets & Audit Logs")
    try:
        t_resp = httpx.get(f"{API_BASE}/api/v1/tickets", timeout=10.0)
        t_resp.raise_for_status()
        all_tickets = t_resp.json()
        for t in all_tickets:
            with st.expander(f"{t['ticket_id']} | {t['status']} | {t['question'][:70]}..."):
                st.json(t)
        st.markdown("### Recent Audit Events")
        l_resp = httpx.get(f"{API_BASE}/api/v1/audit-logs", timeout=10.0)
        l_resp.raise_for_status()
        logs = l_resp.json()
        st.json(logs[:20])
    except Exception as exc:
        st.error(f"Could not fetch history: {exc}")

"""All 12 CAMPUSOS UI modules mapped directly to the LangGraph + CrewAI + A2A + n8n workflow."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

from config import PROJECT_ROOT, Settings
from integrations.n8n_email import verify_email_receipt_imap
from langgraph_workflow.orchestrator import CampusWorkflowOrchestrator
from models import EnquirySubmission, HumanReviewDecision
from ui.theme import claim_badge, render_header, render_kpi
from utils import unified_text_diff


DEMO_SCENARIOS = {
    "Attendance Conflict (72% Exam Eligibility)": {
        "requester_name": "Aarav Sharma",
        "student_program": "B.Tech (UG)",
        "question": "I have 72% attendance due to hospitalization. Can I write my end-semester exams?",
    },
    "Library Rules (PG Borrowing & Fines)": {
        "requester_name": "Riya Verma",
        "student_program": "M.Tech (PG)",
        "question": "How many books can a postgraduate student borrow from the library, for how many days, and what is the overdue fine per day?",
    },
    "Examination & Fee Conflict (Re-eval + Scholarship Late Fee)": {
        "requester_name": "Neha Kulkarni",
        "student_program": "B.Tech (UG)",
        "question": "What is the current answer-script re-evaluation fee per paper, and is the INR 500/week late tuition fee waived if my state scholarship is pending?",
    },
    "Missing Evidence (Out of Scope)": {
        "requester_name": "Kabir Mehta",
        "student_program": "B.Tech (UG)",
        "question": "Can I get a refund on my campus motorcycle parking permit and overnight drone lab access?",
    },
}


def _check_a2a_health(settings: Settings) -> tuple[bool, dict[str, Any]]:
    base = settings.a2a_specialist_url.rstrip("/")
    try:
        r = httpx.get(f"{base}/health", timeout=2.5)
        if r.status_code == 200:
            return True, r.json()
    except Exception as exc:
        return False, {"error": str(exc)}
    return False, {"error": "Unhealthy"}


def _check_n8n_health(settings: Settings) -> tuple[bool, str]:
    try:
        r = httpx.get(f"{settings.n8n_base_url.rstrip('/')}/healthz", timeout=2.5)
        return r.status_code < 500, f"HTTP {r.status_code}"
    except Exception as exc:
        return False, str(exc)


def _run_enquiry(orch: CampusWorkflowOrchestrator, payload: EnquirySubmission) -> dict[str, Any]:
    with st.spinner("Executing Campus Helpdesk pipeline: Classify -> RAG -> CrewAI Analyst -> A2A Specialist -> Quality Reviewer..."):
        return orch.submit_enquiry(payload)


def render_overview(orch: CampusWorkflowOrchestrator, settings: Settings) -> None:
    render_header("01 – Overview", "Live operational KPIs, service health, recent activity, and one-click demo launcher")

    enquiries = orch.db.list_enquiries()
    pending = [e for e in enquiries if e["status"] == "PENDING_HUMAN_APPROVAL"]
    deliveries = orch.db.list_deliveries()
    verified = [d for d in deliveries if d["verification_status"] == "VERIFIED"]
    conflicts = orch.db.list_conflicts()

    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, "Total Enquiries", len(enquiries))
    render_kpi(c2, "Pending HITL", len(pending))
    render_kpi(c3, "Verified Emails", len(verified))
    render_kpi(c4, "Conflicts Flagged", len(conflicts))

    st.markdown("#### Service Health")
    h1, h2, h3 = st.columns(3)
    a2a_ok, a2a_info = _check_a2a_health(settings)
    n8n_ok, n8n_info = _check_n8n_health(settings)
    manifest = orch.rag.list_documents_manifest()

    if a2a_ok:
        h1.success(f"A2A Specialist (:8100): ONLINE — {a2a_info.get('agent_name', 'ok')}")
    else:
        h1.error(f"A2A Specialist (:8100): OFFLINE ({a2a_info.get('error')})")

    if n8n_ok:
        h2.success(f"n8n Automation (:5678): ONLINE ({n8n_info})")
    else:
        h2.warning(f"n8n Automation (:5678): OFFLINE ({n8n_info})")

    h3.info(
        f"ChromaDB KB: {manifest.get('health_status', 'UNKNOWN')} "
        f"({manifest.get('total_documents', 0)} docs / {manifest.get('total_chunks', 0)} chunks)"
    )

    st.markdown("#### One-Click Demo Scenario Launcher")
    cols = st.columns(len(DEMO_SCENARIOS))
    for idx, (label, spec) in enumerate(DEMO_SCENARIOS.items()):
        if cols[idx].button(label, key=f"demo_{idx}", use_container_width=True):
            sub = EnquirySubmission(
                requester_name=spec["requester_name"],
                requester_email=settings.test_inbox_email or "demo-inbox@example.edu",
                student_program=spec["student_program"],
                question=spec["question"],
                is_demo=True,
                source_channel="demo_launcher",
            )
            res = _run_enquiry(orch, sub)
            st.success(f"Launched {res['enquiry_id']} -> Status: {res.get('status')}")
            st.rerun()

    st.markdown("#### Recent Activity")
    if enquiries:
        df = pd.DataFrame(
            [
                {
                    "Enquiry ID": e["enquiry_id"],
                    "Student": e["requester_name"],
                    "Category": e["category"],
                    "Status": e["status"],
                    "Approval": e["approval_status"],
                    "Conflicts": e["conflicts_detected"],
                    "Mode": "Demo" if e["is_demo"] else "Operational",
                    "Updated": e["updated_at"][:19],
                }
                for e in enquiries[:15]
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No enquiries yet. Use the Demo Scenario Launcher above or open 02 – Student Enquiries.")


def render_student_enquiries(orch: CampusWorkflowOrchestrator, settings: Settings) -> None:
    render_header("02 – Student Enquiries", "Submit enquiries, view structured cited answers, evidence, and live status")

    shortcuts = {
        "Attendance": "I have 72% attendance due to hospitalization. Can I write my exams?",
        "Examination": "What is the re-evaluation fee per paper and when are hall tickets issued?",
        "Fees": "I have a pending scholarship acknowledgement. Is the INR 500/week late tuition fee waived?",
        "Library": "How many books can a PG student borrow and what is the overdue fine?",
        "Academic & Administrative": "How does attendance below 75% affect my hall ticket and examination eligibility?",
    }
    st.markdown("**Category Shortcuts:**")
    sc_cols = st.columns(len(shortcuts))
    for i, (cat_label, q_text) in enumerate(shortcuts.items()):
        if sc_cols[i].button(cat_label, key=f"shortcut_{cat_label}", use_container_width=True):
            st.session_state["student_q_input"] = q_text

    with st.form("student_enquiry_form"):
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Student Name", value="Aarav Sharma")
        email_addr = c2.text_input("Student Email (Test Inbox)", value=settings.test_inbox_email or "student@example.edu")
        program = c3.selectbox("Program", ["B.Tech (UG)", "M.Tech (PG)", "PhD", "General"])
        question = st.text_area(
            "Your Question",
            value=st.session_state.get("student_q_input", ""),
            height=100,
        )
        submitted = st.form_submit_button("Submit Enquiry", type="primary")

    if submitted:
        if len(question.strip()) < 5:
            st.warning("Please enter a valid question (at least 5 characters).")
        else:
            sub = EnquirySubmission(
                requester_name=name.strip(),
                requester_email=email_addr.strip(),
                student_program=program,
                question=question.strip(),
                is_demo=False,
                source_channel="student_portal",
            )
            res = _run_enquiry(orch, sub)
            st.session_state["selected_enquiry_id"] = res["enquiry_id"]
            st.success(f"Enquiry {res['enquiry_id']} processed -> {res.get('status')}")

    st.markdown("---")
    enquiries = orch.db.list_enquiries()
    if not enquiries:
        st.info("No enquiries submitted yet.")
        return

    ids = [e["enquiry_id"] for e in enquiries]
    default_idx = ids.index(st.session_state["selected_enquiry_id"]) if st.session_state.get("selected_enquiry_id") in ids else 0
    chosen_id = st.selectbox("Inspect Enquiry Status & Cited Answer", ids, index=default_idx)
    rec = orch.db.get_enquiry(chosen_id)
    if not rec:
        return
    st.session_state["selected_enquiry_id"] = chosen_id
    state = rec["state"]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Status", rec["status"])
    s2.metric("Category", rec["category"] or "Pending")
    s3.metric("Approval", rec["approval_status"])
    s4.metric("Conflicts", "YES" if rec["conflicts_detected"] else "NO")

    st.markdown("#### Draft / Final Cited Response")
    st.info(state.get("final_response") or state.get("draft_answer") or "(No draft generated)")

    if state.get("citations"):
        st.markdown("**Inline Citations:** " + " | ".join(state["citations"]))

    with st.expander("Expandable Retrieved Evidence Passages"):
        for ch in state.get("retrieved_chunks", []):
            st.markdown(
                f"**[Source: {ch['filename']}, Page {ch['page_number']}, {ch['section_heading']}]** "
                f"(Version `{ch.get('version')}` | Sim `{ch.get('similarity')}` | KwCov `{ch.get('keyword_coverage')}`)"
            )
            st.caption(ch.get("text", ""))


def render_agent_operations(orch: CampusWorkflowOrchestrator) -> None:
    render_header("03 – Agent Operations", "Live workflow topology, execution event log, Agent Flight Recorder, and A2A logs")

    svg_path = PROJECT_ROOT / "docs" / "campusos_workflow_diagram.svg"
    png_path = PROJECT_ROOT / "docs" / "campusos_workflow_diagram.png"
    with st.expander("Workflow Architecture Diagram", expanded=True):
        if png_path.exists():
            st.image(str(png_path), use_container_width=True)
        elif svg_path.exists():
            st.markdown(svg_path.read_text(encoding="utf-8"), unsafe_allow_html=True)

    enquiries = orch.db.list_enquiries()
    if enquiries:
        chosen = st.selectbox("Filter by Enquiry ID", ["ALL"] + [e["enquiry_id"] for e in enquiries], key="ops_eid")
        if chosen != "ALL":
            rec = orch.db.get_enquiry(chosen)
            if rec:
                st.markdown("##### Execution Event Log")
                for ev in rec["state"].get("execution_events", []):
                    st.code(ev, language="text")

        eid_filter = None if chosen == "ALL" else chosen
    else:
        eid_filter = None

    st.markdown("#### Agent Flight Recorder")
    flights = orch.db.list_flight_records(enquiry_id=eid_filter)
    if flights:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Enquiry": f["enquiry_id"],
                        "Agent": f["agent_name"],
                        "Stage": f["stage"],
                        "Duration (ms)": f["duration_ms"],
                        "Timestamp": f["timestamp"][:19],
                    }
                    for f in flights
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Inspect Flight Recorder I/O Payloads"):
            st.json(flights[:10])
    else:
        st.info("No flight recorder entries yet.")

    st.markdown("#### A2A Cross-Process Communication Logs")
    a2a_logs = orch.db.list_a2a_logs(enquiry_id=eid_filter)
    if a2a_logs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Enquiry": a["enquiry_id"],
                        "Task ID": a["task_id"],
                        "Status": a["status"],
                        "URL": a["specialist_url"],
                        "Duration (ms)": a["duration_ms"],
                        "Timestamp": a["timestamp"][:19],
                    }
                    for a in a2a_logs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Inspect Raw A2A JSON-RPC Exchanges"):
            st.json(a2a_logs[:5])
    else:
        st.info("No A2A communication logs recorded yet.")


def render_policy_diff_lens(orch: CampusWorkflowOrchestrator) -> None:
    render_header("04 – Policy Diff Lens", "Side-by-side policy comparison, clause diff, version timeline, and authoritative status")

    manifest = orch.rag.list_documents_manifest()
    docs = manifest.get("documents", {})
    doc_names = sorted(docs.keys())

    if len(doc_names) >= 2:
        c1, c2 = st.columns(2)
        default_a = doc_names.index("Attendance_Policy_2025.pdf") if "Attendance_Policy_2025.pdf" in doc_names else 0
        default_b = doc_names.index("Attendance_Policy_2026.pdf") if "Attendance_Policy_2026.pdf" in doc_names else 1
        doc_a = c1.selectbox("Policy Document A", doc_names, index=default_a)
        doc_b = c2.selectbox("Policy Document B", doc_names, index=default_b)

        chunks_a = orch.rag.get_document_chunks_preview(doc_a)
        chunks_b = orch.rag.get_document_chunks_preview(doc_b)
        text_a = "\n\n".join(f"[Page {c['page_number']} | {c['section_heading']}]\n{c['text']}" for c in chunks_a)
        text_b = "\n\n".join(f"[Page {c['page_number']} | {c['section_heading']}]\n{c['text']}" for c in chunks_b)

        col_l, col_r = st.columns(2)
        col_l.markdown(f"**{doc_a}** (Version `{docs[doc_a].get('version')}`, Effective `{docs[doc_a].get('effective_date')}`)")
        col_l.text_area("Doc A Clauses", value=text_a, height=220, disabled=True, key="diff_a")
        col_r.markdown(f"**{doc_b}** (Version `{docs[doc_b].get('version')}`, Effective `{docs[doc_b].get('effective_date')}`)")
        col_r.text_area("Doc B Clauses", value=text_b, height=220, disabled=True, key="diff_b")

        with st.expander("Unified Clause Diff"):
            diff_str = unified_text_diff(text_a, text_b, doc_a, doc_b)
            st.code(diff_str or "No textual differences.", language="diff")

    st.markdown("#### Policy Version Timeline")
    if docs:
        timeline = sorted(
            [
                {
                    "Document": name,
                    "Version": info.get("version"),
                    "Publication Date": info.get("publication_date"),
                    "Effective Date": info.get("effective_date"),
                    "Pages": info.get("page_count"),
                    "Warnings": "; ".join(info.get("warnings", [])) or "None",
                }
                for name, info in docs.items()
            ],
            key=lambda x: str(x["Effective Date"]),
        )
        st.dataframe(pd.DataFrame(timeline), use_container_width=True, hide_index=True)

    st.markdown("#### Detected Conflict Records & Authoritative Status")
    conflicts = orch.db.list_conflicts()
    if not conflicts:
        st.info("No policy conflicts flagged yet. Run the 72% Attendance scenario to inspect live conflict clauses.")
        return

    for c in conflicts:
        p = c["payload"]
        with st.expander(f"[{c['enquiry_id']}] {c['conflict_id']}: {c['topic']} ({c['authoritative_status']})", expanded=True):
            st.markdown(f"- **Doc A (`{c['doc_a']}`):** {p.get('clause_a')}")
            st.markdown(f"- **Doc B (`{c['doc_b']}`):** {p.get('clause_b')}")
            st.caption(p.get("explanation", ""))
            new_status = st.selectbox(
                "Authoritative Status",
                ["UNRESOLVED_CONFLICT", "NEEDS_STAFF_DETERMINATION", "RESOLVED"],
                index=["UNRESOLVED_CONFLICT", "NEEDS_STAFF_DETERMINATION", "RESOLVED"].index(
                    c["authoritative_status"] if c["authoritative_status"] in {"UNRESOLVED_CONFLICT", "NEEDS_STAFF_DETERMINATION", "RESOLVED"} else "UNRESOLVED_CONFLICT"
                ),
                key=f"auth_stat_{c['id']}",
            )
            if st.button("Update Authoritative Status", key=f"btn_auth_{c['id']}"):
                orch.db.update_conflict_authority(c["id"], new_status)
                orch.db.log_audit(c["enquiry_id"], "CONFLICT_AUTHORITY_UPDATED", "staff", {"conflict_id": c["conflict_id"], "status": new_status})
                st.success("Updated authoritative status.")
                st.rerun()


def render_evidence_explorer(orch: CampusWorkflowOrchestrator) -> None:
    render_header("05 – Evidence Explorer", "Claim-level verification badges, similarity vs. factual confidence, and Unanswered Questions Vault")

    enquiries = orch.db.list_enquiries()
    if enquiries:
        eid = st.selectbox("Select Enquiry", [e["enquiry_id"] for e in enquiries], key="ev_eid")
        rec = orch.db.get_enquiry(eid)
        if rec:
            state = rec["state"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Max RAG Similarity", f"{state.get('max_similarity', 0.0):.2f}")
            m2.metric("Keyword Coverage", f"{state.get('keyword_coverage', 0.0):.2f}")
            m3.metric("Reviewer Factual Confidence", f"{state.get('factual_confidence', 0.0):.2f}")

            st.markdown("#### Claim-Level Verification")
            claims = state.get("claim_verifications", [])
            if claims:
                for cv in claims:
                    st.markdown(
                        f"{claim_badge(cv.get('status', 'UNSUPPORTED'))} **{cv.get('claim')}**  \n"
                        f"Citation: `{cv.get('citation', 'N/A')}` — {cv.get('notes', '')}",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No claim verification records for this enquiry.")

    st.markdown("#### Unanswered Questions Vault")
    vault = orch.db.list_unanswered()
    if not vault:
        st.info("Unanswered Questions Vault is empty.")
        return

    for item in vault:
        with st.expander(f"[{item['status']}] {item['enquiry_id']}: {item['question'][:80]}"):
            st.write(f"**Reason:** {item['reason']}")
            st.write(f"**Max Similarity:** {item['max_similarity']} | **Keyword Coverage:** {item['keyword_coverage']}")
            note = st.text_input("Staff Clarification / Resolution Note", value=item["resolution_note"], key=f"vault_note_{item['id']}")
            c_a, c_b = st.columns(2)
            if c_a.button("Save Clarification", key=f"vault_save_{item['id']}"):
                orch.db.update_unanswered_status(item["id"], "CLARIFIED", note)
                st.success("Clarification saved.")
                st.rerun()
            if c_b.button("Retry Enquiry Against Current KB", key=f"vault_retry_{item['id']}", type="primary"):
                orig = orch.db.get_enquiry(item["enquiry_id"])
                if orig:
                    new_sub = EnquirySubmission(
                        requester_name=orig["requester_name"],
                        requester_email=orig["requester_email"],
                        student_program=orig["student_program"],
                        question=orig["question"],
                        is_demo=orig["is_demo"],
                        source_channel="vault_retry",
                    )
                    res = _run_enquiry(orch, new_sub)
                    orch.db.update_unanswered_status(item["id"], "RETRIED", f"Retried as {res['enquiry_id']}")
                    st.success(f"Retried as {res['enquiry_id']} -> {res.get('status')}")
                    st.rerun()


def render_approval_desk(orch: CampusWorkflowOrchestrator) -> None:
    render_header("06 – Approval Desk", "LangGraph HITL checkpoint queue: Approve & Send, Edit & Revalidate, Request Revision, or Reject")

    pending = orch.db.list_enquiries(status="PENDING_HUMAN_APPROVAL")
    if not pending:
        st.info("No enquiries currently paused at the LangGraph human_approval_gate.")
        return

    for rec in pending:
        eid = rec["enquiry_id"]
        state = rec["state"]
        with st.expander(f"{eid} | {rec['requester_name']} | {rec['category']} | Conflicts={rec['conflicts_detected']}", expanded=True):
            st.markdown(f"**Question:** {rec['question']}")
            if state.get("escalation_reasons"):
                st.warning("Escalation Reasons: " + " | ".join(state["escalation_reasons"]))

            if state.get("conflict_clauses"):
                st.error("Flagged Circular Conflicts:")
                for c in state["conflict_clauses"]:
                    st.markdown(f"- **{c.get('topic')}**: `{c.get('doc_a')}` ({c.get('clause_a')}) **vs** `{c.get('doc_b')}` ({c.get('clause_b')})")

            st.markdown("**Citations:** " + (", ".join(state.get("citations", [])) or "None"))
            edited_text = st.text_area(
                "Response Text (edit before clicking EDIT & REVALIDATE or APPROVE & SEND)",
                value=state.get("draft_answer", ""),
                height=170,
                key=f"hitl_edit_{eid}",
            )
            c_r1, c_r2 = st.columns(2)
            reviewer_name = c_r1.text_input("Reviewer Name", value="Dr. Meera Nair (Academic Affairs)", key=f"hitl_rev_{eid}")
            notes = c_r2.text_input("Reviewer Notes / Revision Instructions", value="Verified against campus circulars.", key=f"hitl_notes_{eid}")

            b1, b2, b3, b4 = st.columns(4)
            if b1.button("APPROVE & SEND", key=f"act_app_{eid}", type="primary", use_container_width=True):
                res = orch.submit_human_decision(
                    eid,
                    HumanReviewDecision(action="APPROVED", reviewer_name=reviewer_name, reviewer_notes=notes, edited_response=edited_text),
                )
                st.success(f"{eid} APPROVED -> Delivery: {res.get('delivery_result', {}).get('verification_status')}")
                st.rerun()

            if b2.button("EDIT & REVALIDATE", key=f"act_edit_{eid}", use_container_width=True):
                res = orch.submit_human_decision(
                    eid,
                    HumanReviewDecision(action="EDITED", reviewer_name=reviewer_name, reviewer_notes=notes, edited_response=edited_text),
                )
                st.success(f"{eid} EDITED & REVALIDATED -> Delivery: {res.get('delivery_result', {}).get('verification_status')}")
                st.rerun()

            if b3.button("REQUEST REVISION", key=f"act_rev_{eid}", use_container_width=True):
                res = orch.submit_human_decision(
                    eid,
                    HumanReviewDecision(action="REQUEST_REVISION", reviewer_name=reviewer_name, reviewer_notes=notes, revision_comments=notes),
                )
                st.info(f"{eid} sent back to CrewAI Enquiry Analyst -> Status: {res.get('status')}")
                st.rerun()

            if b4.button("REJECT (NO EMAIL)", key=f"act_rej_{eid}", use_container_width=True):
                res = orch.submit_human_decision(
                    eid,
                    HumanReviewDecision(action="REJECTED", reviewer_name=reviewer_name, reviewer_notes=notes),
                )
                st.warning(f"{eid} REJECTED -> {res.get('delivery_result', {}).get('verification_status')}")
                st.rerun()


def render_decision_replay(orch: CampusWorkflowOrchestrator) -> None:
    render_header("07 – Decision Replay", "Chronological Steps 01–11 reconstructed from SQLite for any enquiry")
    enquiries = orch.db.list_enquiries()
    if not enquiries:
        st.info("No enquiries available to replay.")
        return

    eid = st.selectbox("Select Enquiry to Replay", [e["enquiry_id"] for e in enquiries], key="replay_eid")
    steps = orch.db.get_replay_steps(eid)
    if not steps:
        st.info("No replay steps logged for this enquiry.")
        return

    for step in steps:
        with st.expander(f"Step {step['step_number']} — {step['step_name']} [{step['status']}] | {step['summary']}"):
            st.caption(f"Timestamp: {step['timestamp']}")
            st.json(step["payload"])


def render_knowledge_base(orch: CampusWorkflowOrchestrator) -> None:
    render_header("08 – Knowledge Base", "Upload PDF/TXT policies, override metadata, inspect chunk previews, and re-index ChromaDB")

    with st.expander("Upload New Policy Document"):
        uploaded = st.file_uploader("Choose PDF, TXT, or MD file", type=["pdf", "txt", "md"])
        c1, c2, c3 = st.columns(3)
        ver = c1.text_input("Version Override (optional)", placeholder="2026.3")
        pub = c2.text_input("Publication Date Override", placeholder="2026-10-01")
        eff = c3.text_input("Effective Date Override", placeholder="2026-10-15")
        if st.button("Upload & Index Document", type="primary") and uploaded is not None:
            dest = orch.rag.docs_dir / uploaded.name
            dest.write_bytes(uploaded.getvalue())
            if ver or pub or eff:
                orch.rag.set_document_metadata_override(uploaded.name, ver or None, pub or None, eff or None)
            manifest = orch.rag.rebuild_index()
            st.success(f"Uploaded {uploaded.name} and rebuilt index ({manifest['total_chunks']} chunks).")
            st.rerun()

    if st.button("Rebuild ChromaDB Index & Refresh kb_manifest.json"):
        manifest = orch.rag.rebuild_index()
        st.success(f"Re-indexed {manifest['total_documents']} docs / {manifest['total_chunks']} chunks. Health: {manifest['health_status']}")
        st.rerun()

    manifest = orch.rag.list_documents_manifest()
    docs = manifest.get("documents", {})
    for name, info in docs.items():
        warns = info.get("warnings", [])
        label = f"{name} | v{info.get('version')} | Effective {info.get('effective_date')} | {info.get('chunk_count')} chunks"
        with st.expander(label):
            if warns:
                st.warning("Warnings: " + "; ".join(warns))
            st.json(info)
            previews = orch.rag.get_document_chunks_preview(name)
            st.markdown(f"**Chunk Previews ({len(previews)}):**")
            for p in previews[:4]:
                st.caption(f"Page {p['page_number']} • {p['section_heading']}: {p['text'][:220]}...")
            if st.button(f"Remove {name} & Re-index", key=f"rm_{name}"):
                (orch.rag.docs_dir / name).unlink(missing_ok=True)
                orch.rag.rebuild_index()
                st.rerun()


def render_analytics(orch: CampusWorkflowOrchestrator) -> None:
    render_header("09 – Analytics", "Category distribution, outcomes, enquiry trends, top questions, and Operational vs. Demo split")
    enquiries = orch.db.list_enquiries(limit=500)
    if not enquiries:
        st.info("No enquiries yet to analyze.")
        return

    df = pd.DataFrame(enquiries)
    df["mode"] = df["is_demo"].map(lambda x: "Demo" if x else "Operational")
    df["date"] = df["created_at"].str.slice(0, 10)

    c1, c2 = st.columns(2)
    fig_cat = px.bar(df["category"].value_counts().reset_index(), x="category", y="count", title="Enquiries by Category", color_discrete_sequence=["#FFD600"])
    fig_cat.update_layout(template="plotly_dark", paper_bgcolor="#141414", plot_bgcolor="#141414")
    c1.plotly_chart(fig_cat, use_container_width=True)

    fig_out = px.pie(df, names="status", title="Workflow Outcomes", color_discrete_sequence=["#FFD600", "#10B981", "#EF4444", "#F59E0B", "#3B82F6"])
    fig_out.update_layout(template="plotly_dark", paper_bgcolor="#141414")
    c2.plotly_chart(fig_out, use_container_width=True)

    c3, c4 = st.columns(2)
    trend = df.groupby("date").size().reset_index(name="enquiries")
    fig_trend = px.line(trend, x="date", y="enquiries", markers=True, title="Enquiry Trend Over Time", color_discrete_sequence=["#FFD600"])
    fig_trend.update_layout(template="plotly_dark", paper_bgcolor="#141414", plot_bgcolor="#141414")
    c3.plotly_chart(fig_trend, use_container_width=True)

    split = df["mode"].value_counts().reset_index()
    fig_split = px.bar(split, x="mode", y="count", title="Operational vs. Demo Split", color_discrete_sequence=["#FFD600"])
    fig_split.update_layout(template="plotly_dark", paper_bgcolor="#141414", plot_bgcolor="#141414")
    c4.plotly_chart(fig_split, use_container_width=True)

    st.markdown("#### Top Questions")
    top_q = Counter(e["question"] for e in enquiries).most_common(10)
    st.dataframe(pd.DataFrame(top_q, columns=["Question", "Count"]), use_container_width=True, hide_index=True)


def render_audit_ledger(orch: CampusWorkflowOrchestrator) -> None:
    render_header("10 – Audit Ledger", "Immutable governance audit trail and email delivery / IMAP verification records")

    st.markdown("#### Email Deliveries & IMAP Receipt Verification")
    deliveries = orch.db.list_deliveries()
    if deliveries:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Enquiry": d["enquiry_id"],
                        "Recipient": d["recipient"],
                        "SMTP": d["smtp_status"],
                        "Verification": d["verification_status"],
                        "Message-ID": d["message_id"],
                        "n8n Exec": d["n8n_execution_id"],
                        "Idempotency": d["idempotency_key"][:14] + "...",
                        "Updated": d["updated_at"][:19],
                    }
                    for d in deliveries
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Inspect IMAP Proofs"):
            st.json(deliveries[:10])
    else:
        st.info("No email deliveries attempted yet.")

    st.markdown("#### Immutable Governance Audit Ledger")
    ledger = orch.db.list_audit_ledger()
    if ledger:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": row["id"],
                        "Enquiry": row["enquiry_id"],
                        "Event": row["event_type"],
                        "Actor": row["actor"],
                        "Timestamp": row["timestamp"][:19],
                    }
                    for row in ledger
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Inspect Latest Ledger Entries"):
            st.json(ledger[:15])
    else:
        st.info("Audit ledger is currently empty.")


def render_integrations(orch: CampusWorkflowOrchestrator, settings: Settings) -> None:
    render_header("11 – Integrations", "Live A2A AgentCard & n8n health checks, workflow JSON viewer, and manual IMAP re-verification")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### A2A Policy Specialist (:8100)")
        ok, info = _check_a2a_health(settings)
        if ok:
            st.success("Connected to separate A2A server process")
            try:
                card = httpx.get(f"{settings.a2a_specialist_url.rstrip('/')}/.well-known/agent-card.json", timeout=3.0).json()
                st.json(card)
            except Exception as exc:
                st.warning(f"AgentCard fetch failed: {exc}")
        else:
            st.error(f"A2A Specialist offline: {info}")

    with c2:
        st.markdown("#### n8n Automation Server (:5678)")
        n_ok, n_msg = _check_n8n_health(settings)
        if n_ok:
            st.success(f"n8n reachable ({n_msg})")
        else:
            st.warning(f"n8n offline ({n_msg})")

        wf_path = PROJECT_ROOT / "n8n" / "campus_helpdesk_workflow.json"
        if wf_path.exists():
            with st.expander("View Exported n8n Workflow JSON"):
                st.json(json.loads(wf_path.read_text(encoding="utf-8")))

    st.markdown("#### Manual IMAP Receipt Re-Verification")
    deliveries = orch.db.list_deliveries()
    default_eid = deliveries[0]["enquiry_id"] if deliveries else ""
    target_eid = st.text_input("Enquiry ID to Verify in Target Mailbox", value=default_eid)
    if st.button("Run Independent IMAP Verification", type="primary") and target_eid.strip():
        res = verify_email_receipt_imap(target_eid.strip(), wait_seconds=10, settings=settings)
        st.json(res)


def render_settings(settings: Settings) -> None:
    render_header("12 – Settings", "Secret-safe runtime configuration summary (Settings.safe_summary())")
    st.json(settings.safe_summary())

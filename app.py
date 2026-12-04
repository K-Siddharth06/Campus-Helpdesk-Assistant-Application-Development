"""CAMPUSOS – Intelligent Campus Operations (12-Module Yellow-and-Black Streamlit App)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings  # noqa: E402
from langgraph_workflow.orchestrator import CampusWorkflowOrchestrator  # noqa: E402
from ui.modules import (  # noqa: E402
    render_agent_operations,
    render_analytics,
    render_approval_desk,
    render_audit_ledger,
    render_decision_replay,
    render_evidence_explorer,
    render_integrations,
    render_knowledge_base,
    render_overview,
    render_policy_diff_lens,
    render_settings,
    render_student_enquiries,
)
from ui.theme import inject_campusos_theme  # noqa: E402


st.set_page_config(
    page_title="CAMPUSOS – Intelligent Campus Operations",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_campusos_theme()


@st.cache_resource
def get_orchestrator() -> CampusWorkflowOrchestrator:
    return CampusWorkflowOrchestrator()


settings = get_settings()
orch = get_orchestrator()

MODULES = [
    "01 – Overview",
    "02 – Student Enquiries",
    "03 – Agent Operations",
    "04 – Policy Diff Lens",
    "05 – Evidence Explorer",
    "06 – Approval Desk",
    "07 – Decision Replay",
    "08 – Knowledge Base",
    "09 – Analytics",
    "10 – Audit Ledger",
    "11 – Integrations",
    "12 – Settings",
]

with st.sidebar:
    st.markdown(
        '<div style="padding:8px 4px 12px 4px;">'
        '<span style="color:#FFD600;font-size:1.35rem;font-weight:900;letter-spacing:0.06em;">⚡ CAMPUSOS</span><br/>'
        '<span style="color:#A1A1AA;font-size:0.78rem;">Intelligent Campus Operations</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    selected = st.radio("Navigation", MODULES, label_visibility="collapsed")
    pending_count = len(orch.db.list_enquiries(status="PENDING_HUMAN_APPROVAL"))
    st.markdown("---")
    st.caption(f"Pending HITL Approvals: **{pending_count}**")
    st.caption(f"A2A Specialist: `{settings.a2a_specialist_url}`")
    st.caption(f"LLM: `{settings.llm_provider}/{settings.llm_model}`")

if selected == "01 – Overview":
    render_overview(orch, settings)
elif selected == "02 – Student Enquiries":
    render_student_enquiries(orch, settings)
elif selected == "03 – Agent Operations":
    render_agent_operations(orch)
elif selected == "04 – Policy Diff Lens":
    render_policy_diff_lens(orch)
elif selected == "05 – Evidence Explorer":
    render_evidence_explorer(orch)
elif selected == "06 – Approval Desk":
    render_approval_desk(orch)
elif selected == "07 – Decision Replay":
    render_decision_replay(orch)
elif selected == "08 – Knowledge Base":
    render_knowledge_base(orch)
elif selected == "09 – Analytics":
    render_analytics(orch)
elif selected == "10 – Audit Ledger":
    render_audit_ledger(orch)
elif selected == "11 – Integrations":
    render_integrations(orch, settings)
elif selected == "12 – Settings":
    render_settings(settings)

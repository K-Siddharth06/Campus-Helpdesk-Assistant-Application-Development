# Campus Helpdesk Assistant — Workflow Diagram

```mermaid
flowchart TD
    U["Student / Staff Enquiry"] --> N8N_IN["n8n Webhook: /webhook/campus-enquiry"]
    N8N_IN --> API_IN["FastAPI Orchestrator: /api/v1/enquiries"]
    API_IN --> LG_ENQ["LangGraph Node 1: CrewAI Enquiry Agent (Triage & Search Queries)"]
    LG_ENQ --> LG_RAG["LangGraph Node 2: RAG Retriever (ChromaDB + Page/Section Citations)"]
    LG_RAG --> A2A_CLI["LangGraph Node 3: A2A Protocol Client"]
    A2A_CLI -- "A2A AgentCard + JSON-RPC message/send" --> A2A_SRV["Separate Process: A2A Policy Specialist Server (:8001)"]
    A2A_SRV --> CREW_SPEC["CrewAI Policy Specialist Agent (Conflict & Missing-Evidence Audit)"]
    CREW_SPEC -- "A2A Task + Artifact (SpecialistAssessment)" --> A2A_CLI
    A2A_CLI --> LG_REV["LangGraph Node 4: CrewAI Enquiry + Response Reviewer Crew"]
    LG_REV --> GATE{"Conflicts, Missing Evidence, or Exception?"}

    GATE -- "No (Routine & Clear)" --> AUTO["LangGraph: auto_approve"]
    AUTO --> LOG_AUTO["n8n: Record Initial Outcome"]

    GATE -- "Yes (Escalate to Human)" --> HITL["LangGraph interrupt(): PENDING_HUMAN_APPROVAL"]
    HITL --> N8N_WAIT["n8n Wait Node (Paused on resumeUrl)"]
    HITL --> UI["Streamlit Staff Review UI"]
    UI -- "Staff Clicks Approve / Reject" --> API_DEC["FastAPI: /api/v1/tickets/{id}/decision"]
    API_DEC --> LG_RES["LangGraph Command(resume=decision)"]
    LG_RES -- "POST resumeUrl" --> N8N_WAIT
    N8N_WAIT --> LOG_FINAL["n8n: Record Final Outcome (/api/v1/outcomes/log)"]
    LOG_FINAL --> DEC_GATE{"Staff Approved?"}
    DEC_GATE -- "Approve" --> SMTP["n8n Email Send (SMTP) -> Test Inbox"]
    SMTP --> IMAP["IMAP Receipt Verification (scripts/verify_email_receipt.py)"]
    DEC_GATE -- "Reject" --> REJ["Email Suppressed & Rejection Audited"]
```

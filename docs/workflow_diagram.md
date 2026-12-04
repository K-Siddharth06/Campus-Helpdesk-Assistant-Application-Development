# Campus Helpdesk Assistant – End-to-End Workflow Diagram

![Campus Helpdesk Assistant Workflow Diagram](campusos_workflow_diagram.png)

```mermaid
flowchart TD
    S01["01. receive_enquiry<br/>Assign ENQ ID + Audit Ledger"] --> S02["02. classify_enquiry<br/>Attendance / Exam / Fees / Library / Admin / OOS"]
    S02 --> S03["03. retrieve_evidence<br/>ChromaDB + Similarity &amp; Keyword Coverage"]
    S03 -- "Insufficient" --> VAULT["Log in Unanswered Questions Vault"]
    S03 --> S04["04. invoke_enquiry_agent (CrewAI Agent 1)<br/>Cited Draft + Flight Recorder"]
    VAULT --> S04
    S04 --> S05["05-06. contact_a2a_specialist<br/>Separate Process :8100 (AgentCard + JSON-RPC)"]
    S05 --> S07["07-08. review_response (CrewAI Agent 3)<br/>Claim Audit: SUPPORTED / PARTIAL / UNSUPPORTED"]
    S07 -- "REQUEST_REVISION (&lt; MAX_REVISION_CYCLES)" --> PREP["prepare_revision"]
    PREP --> S04
    S07 -- "ESCALATE_TO_HUMAN / APPROVE_FOR_HUMAN_REVIEW" --> S09["09. human_approval_gate<br/>LangGraph interrupt() + SqliteSaver"]

    S09 -- "REJECTED" --> REJ["record_rejection -> NOT_SENT_REJECTED"]
    S09 -- "REQUEST_REVISION" --> PREP
    S09 -- "EDITED" --> REVAL["revalidate_edited_response"] --> FIN["finalise_response"]
    S09 -- "APPROVED" --> FIN

    FIN --> S10["10. trigger_n8n_and_deliver (:5678)<br/>SHA-256 Idempotency -> Webhook -> IF Verified -> SMTP"]
    S10 --> S11["11. verify_email_receipt_imap()<br/>Independent IMAP4_SSL Mailbox Proof -> VERIFIED"]
```

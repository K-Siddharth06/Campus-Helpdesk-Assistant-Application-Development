# Campus Helpdesk Assistant

A multi-agent, policy-grounded **Campus Helpdesk Assistant** built with **LangGraph** (`SqliteSaver`), **CrewAI**, **ChromaDB RAG** (`all-MiniLM-L6-v2`), the **Agent-to-Agent (A2A) protocol** (`a2a-sdk`), a **12-module yellow-and-black Streamlit UI**, and **n8n** workflow automation with independent **IMAP** email receipt verification.

---

## 1. System Topology (3 Cooperating Processes + 2 Persistent Stores)

1. **Main Application (`app.py` + `langgraph_workflow/` + `agents/` + `rag/`)** — Port `8501`
   - Serves the 12-module yellow-and-black Streamlit web interface.
   - Runs **LangGraph** as the central 11-step state machine, **ChromaDB** (`all-MiniLM-L6-v2`) for semantic + keyword retrieval, and **CrewAI** for **Agent 1 (Student Enquiry Analyst)** and **Agent 3 (Policy Compliance & Response Quality Reviewer)**.
2. **A2A Policy Specialist (`a2a_specialist/server.py`)** — Separate OS Process, Port `8100`
   - Runs via FastAPI + Uvicorn + `a2a-sdk` exposing `/.well-known/agent-card.json`, `/health`, and the A2A JSON-RPC `/` endpoint.
   - Runs **CrewAI Agent 2 (Policy Specialist)** and `analyze_policy_evidence()` to detect version conflicts and missing evidence without assuming newer files automatically supersede older cohorts.
3. **n8n Automation Server (`npx n8n`)** — Port `5678` + SMTP / IMAP
   - Executes `n8n/campus_helpdesk_workflow.json` via webhook after human approval, re-checks `IF Human Approval Verified`, logs outcomes, sends SMTP email, and returns `execution_id` and `message_id` for independent IMAP receipt verification.
4. **Persistent Stores**
   - **ChromaDB (`data/chroma_db/`) + `data/kb_manifest.json`**: Page- and section-aware policy chunks, version/date metadata, and KB health status.
   - **SQLite (`data/campusos.db` & `data/langgraph_checkpoints.db`)**: Enquiries, LangGraph `SqliteSaver` HITL checkpoints, Decision Replay (`01–11`), Agent Flight Recorder traces, A2A logs (`logs/a2a_specialist.jsonl`), Conflict Records, Unanswered Questions Vault, Email Deliveries (with SHA-256 idempotency), and immutable Audit Ledger.

---

## 2. Workflow Architecture & Diagram

![Campus Helpdesk Assistant Workflow Diagram](docs/campusos_workflow_diagram.png)

Full Mermaid & vector diagrams: [docs/workflow_diagram.md](docs/workflow_diagram.md) • [docs/campusos_workflow_diagram.svg](docs/campusos_workflow_diagram.svg)

### 11-Step Execution Flow (`thread_id = enquiry_id`)

| Step | Node | Summary |
|---|---|---|
| `01` | `receive_enquiry` | Assigns `ENQ-...` ID, initializes `CampusWorkflowState`, logs `ENQUIRY_RECEIVED`. |
| `02` | `classify_enquiry` | Classifies into Attendance, Examination, Fees, Library, Academic & Administrative, or Out of Scope. |
| `03` | `retrieve_evidence` | Queries ChromaDB via `CampusRAGPipeline.retrieve()`, checks cosine similarity **and** `keyword_coverage`; logs gaps to Unanswered Questions Vault. |
| `04` | `invoke_enquiry_agent` | Runs CrewAI Agent 1 (**Student Enquiry Analyst**) with `[Source: Filename, Page X, Section Y]` citations + Flight Recorder logging. |
| `05–06` | `contact_a2a_specialist` | Calls separate-process A2A Specialist (`:8100`) via `AgentCard` + JSON-RPC; detects `ConflictClause` pairs (e.g., `Attendance_Policy_2025.pdf` vs `Attendance_Policy_2026.pdf`). |
| `07–08` | `review_response` | Runs CrewAI Agent 3 (**Quality Reviewer**) for claim-level verification (`SUPPORTED`, `PARTIAL`, `UNSUPPORTED`); emits `REQUEST_REVISION` (loop capped by `MAX_REVISION_CYCLES`), `ESCALATE_TO_HUMAN`, or `APPROVE_FOR_HUMAN_REVIEW`. |
| `09` | `human_approval_gate` | LangGraph `interrupt(...)` persisted in `data/langgraph_checkpoints.db`; resumes via `Command(resume=...)` with `APPROVED`, `EDITED` (`revalidate_edited_response`), `REQUEST_REVISION`, or `REJECTED` (`NOT_SENT_REJECTED`). |
| `10–11` | `trigger_n8n` | Guards `approval_status`, computes SHA-256 `idempotency_key`, triggers n8n webhook (`:5678`), and verifies actual inbox delivery via `verify_email_receipt_imap()`. |

---

## 3. The 12 UI Modules

| Module | Purpose |
|---|---|
| `01 – Overview` | Live KPIs, A2A/n8n/Chroma health, recent activity, one-click demo scenario launcher |
| `02 – Student Enquiries` | Student portal, category shortcuts, cited answers, expandable evidence, status tracker |
| `03 – Agent Operations` | Workflow diagram, execution event log, Agent Flight Recorder, A2A logs |
| `04 – Policy Diff Lens` | Side-by-side policy comparison, clause diff, version timeline, authoritative status |
| `05 – Evidence Explorer` | Claim badges (`SUPPORTED`/`PARTIAL`/`UNSUPPORTED`), confidence metrics, Unanswered Questions Vault |
| `06 – Approval Desk` | LangGraph HITL queue: `APPROVE & SEND`, `EDIT & REVALIDATE`, `REQUEST REVISION`, `REJECT` |
| `07 – Decision Replay` | Chronological Steps `01–11` reconstructed from SQLite for any enquiry |
| `08 – Knowledge Base` | PDF/TXT upload, metadata overrides, chunk previews, warnings, remove & re-index |
| `09 – Analytics` | Category distribution, outcomes, trends, top questions, Operational vs. Demo split |
| `10 – Audit Ledger` | Immutable governance audit trail and email delivery/IMAP verification records |
| `11 – Integrations` | Live A2A AgentCard & n8n health checks, workflow JSON viewer, manual IMAP re-verify |
| `12 – Settings` | Secret-safe configuration summary (`Settings.safe_summary()`) |

---

## 4. Setup & Run Instructions

### Prerequisites & Install
```bash
pip install -r requirements.txt
copy .env.example .env
# Edit .env locally with your LLM key (Gemini / Groq / OpenAI / Ollama) and SMTP/IMAP credentials
```

### Start Services
Terminal 1 — **Separate-Process A2A Policy Specialist (Port 8100)**:
```bash
python -m a2a_specialist.server
```

Terminal 2 — **12-Module Campus Helpdesk Assistant Streamlit App (Port 8501)**:
```bash
streamlit run app.py --server.port 8501
```
*(Or run `scripts/start_all.ps1` on Windows.)*

Terminal 3 — **n8n Automation Server (Port 5678)**:
```bash
npx n8n
```
Import [n8n/campus_helpdesk_workflow.json](n8n/campus_helpdesk_workflow.json), attach your SMTP credential to **Send Email: SMTP Delivery**, and activate the workflow.

---

## 5. Tests & Evidence

```bash
pytest -v tests/test_campusos.py
python scripts/run_live_demo.py
python scripts/verify_email_receipt.py --enquiry-id ENQ-XXXXXXXX --wait-seconds 45
```

Evidence artifacts are stored in `evidence/` (`rag_and_a2a_sample.json`, `hitl_decisions.json`, and `email_receipt_verified.json` after IMAP check).

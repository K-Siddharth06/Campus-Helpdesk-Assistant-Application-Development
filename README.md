# Campus Helpdesk Assistant

A multi-agent, policy-grounded **Campus Helpdesk Assistant** built with **CrewAI**, **LangGraph**, the **Agent-to-Agent (A2A) protocol**, **ChromaDB RAG**, **Human-in-the-Loop (HITL)** staff review via **Streamlit**, and **n8n** workflow automation with real SMTP email delivery and IMAP receipt verification.

---

## 1. Problem Statement

University students and staff frequently ask questions about **attendance requirements, examination eligibility and re-evaluation, semester fees and scholarships, and central library rules**. Campus policies are spread across multi-page handbooks and newer amendment circulars that sometimes **contradict earlier rules** or omit edge cases.

This application:
- Grounds answers in indexed college policy PDFs via **RAG** and cites exact **source file, page number, and section**.
- Coordinates three distinct **CrewAI** agents (**Enquiry**, **Policy Specialist**, **Response Reviewer**).
- Isolates the **Policy Specialist** in a **separate OS process** reached over the official **A2A protocol** (`a2a-sdk`, AgentCard discovery + JSON-RPC `message/send`).
- Uses **LangGraph** for shared state, conditional routing, and `interrupt()`-based **Human-in-the-Loop (HITL)** escalation whenever circulars conflict, evidence is missing, or a student requests a discretionary exception.
- Uses **n8n** to receive inbound enquiries, record outcomes, wait for staff approval, and send the **human-approved** response via real SMTP email to a test inbox, followed by automated **IMAP receipt verification**.

---

## 2. Agent Roles

| Agent | Framework & Process | Responsibilities |
|---|---|---|
| **1. Enquiry Agent** (`src/agents/crew_agents.py`) | CrewAI (Main Orchestrator Process) | Triages incoming questions across attendance, exams, fees, and library; generates targeted RAG search queries; flags exceptional/discretionary requests; collaborates with the Response Reviewer to draft empathetic, cited replies. |
| **2. Policy Specialist Agent** (`src/a2a_specialist/`) | CrewAI inside **Separate A2A Server Process** (`:8001`) | Exposed via A2A AgentCard (`/.well-known/agent-card.json`) and JSON-RPC (`/`). Audits retrieved RAG passages, detects **conflicting circulars**, identifies **missing evidence**, and recommends human escalation. |
| **3. Response Reviewer Agent** (`src/agents/crew_agents.py`) | CrewAI (Main Orchestrator Process) | Audits the draft reply against retrieved passages and the A2A specialist's assessment, verifies `[filename.pdf, p. X, Section Y]` citations, enforces conflict/missing-evidence disclosures, and sets final human-approval gating. |

---

## 3. Architecture & Workflow Diagram

See [docs/workflow_diagram.md](docs/workflow_diagram.md) and [docs/workflow_diagram.svg](docs/workflow_diagram.svg).

```
Student / Staff -> n8n Webhook (/webhook/campus-enquiry)
                -> FastAPI Backend (:8000) /api/v1/enquiries
                -> LangGraph StateGraph:
                     1. enquiry_intake (CrewAI Enquiry Agent)
                     2. rag_retrieval (ChromaDB over data/documents/*.pdf)
                     3. a2a_policy_specialist (A2A JSON-RPC -> Separate Process :8001)
                     4. response_review (CrewAI Enquiry + Response Reviewer Crew)
                     5. Conditional Gate:
                          - Conflict / Missing Evidence / Exception -> interrupt() HITL Queue
                          - Clear Routine Query -> auto_approve
                -> Staff Review (Streamlit UI) -> Approve or Reject
                -> LangGraph Command(resume=...) -> n8n resumeUrl callback
                -> n8n logs final outcome (/api/v1/outcomes/log)
                -> If Approved: n8n SMTP Email Send -> Test Inbox -> IMAP Verification
```

---

## 4. Sample Policy Documents & Conflict Scenarios

Located in `data/documents/` (generated deterministically via `scripts/generate_sample_docs.py`):

1. `academic_attendance_handbook_2025.pdf` (3 pages) — Sec 1.1 (75% attendance), Sec 1.2 (65%–74% medical condonation), Sec 2.1 (Hall tickets), Sec 2.2 (Re-eval fee ₹500, Supplementary ₹1,200).
2. `circular_2026_attendance_amendment.pdf` (1 page) — **Conflicts with 2025 Handbook**: raises lab/studio attendance to **80%** (Sec 1.1) and raises medical condonation floor to **70%** (Sec 1.2) while noting Senate clarification is pending for pre-2025 batches.
3. `fees_and_scholarships_policy_2026.pdf` (2 pages) — Sec 3.1 (Aug 15/Jan 15 deadlines, ₹500/week late penalty), Sec 3.2 (Refund schedule), Sec 3.3 (Merit scholarships).
4. `circular_2026_fee_and_reeval_amendment.pdf` (1 page) — **Conflicts with Fees Policy & 2025 Handbook**: temporarily waives ₹500/week late fee for scholarship applicants through Nov 30, 2026 (Sec 3.1) and raises re-evaluation fee from ₹500 to **₹1,000/paper** (Sec 2.2).
5. `library_rules_and_circulation_2026.pdf` (2 pages) — Clean baseline rules: Sec 4.1 (UG 4 books/14d, PG 6 books/21d), Sec 4.2 (₹5/day overdue fine, lost book replacement + ₹250 fee, remote SSO access).

---

## 5. Setup & Dependencies

### Prerequisites
- Python 3.11+
- Node.js 20+ (for running `n8n` locally via `npx n8n` or global install)
- LLM API key (OpenAI or Gemini) **or** local Ollama
- Test email account with SMTP + IMAP enabled (e.g., Gmail App Password or Mailtrap/Ethereal)

### Installation

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd campus-helpdesk-assistant
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and fill in your credentials locally (`.env` is gitignored):

```bash
copy .env.example .env
```

Key variables in `.env`:
- `LLM_PROVIDER`: `openai`, `gemini`, or `ollama`
- `LLM_MODEL`: e.g. `gpt-4o-mini` or `llama3.1`
- `EMBEDDING_PROVIDER`: `openai` or `huggingface`
- `A2A_SPECIALIST_URL`: `http://127.0.0.1:8001`
- `SMTP_*` and `IMAP_*` / `TEST_INBOX_EMAIL`: credentials for real email sending and IMAP receipt verification.

---

## 6. Run Instructions

Start each component in its own terminal (from the repository root):

### Step 1: Generate Sample Documents (already committed, optional rebuild)
```bash
python scripts/generate_sample_docs.py
```

### Step 2: Start the A2A Policy Specialist Server (Separate Process, Port 8001)
```bash
python -m src.a2a_specialist.server
```
Verify its A2A Agent Card at `http://127.0.0.1:8001/.well-known/agent-card.json`.

### Step 3: Start the FastAPI Backend Orchestrator (Port 8000)
```bash
python -m src.api.app
```

### Step 4: Start the Streamlit Staff Review & Enquiry UI (Port 8501)
```bash
streamlit run src/ui/streamlit_app.py
```

### Step 5: Import & Activate the n8n Workflow (Port 5678)
```bash
npx n8n
```
1. Open `http://localhost:5678`.
2. Import `n8n/campus_helpdesk_workflow.json`.
3. Open the **Send Email: Human-Approved Output** node and attach your SMTP credential (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`).
4. Toggle the workflow **Active** (uses production webhook `http://localhost:5678/webhook/campus-enquiry`).

### Step 6: Trigger End-to-End Flow & Verify Real Email Receipt
1. Submit a conflicting enquiry (e.g., *"I have 67% attendance in a lab course due to hospitalization..."*) via the Streamlit UI (**n8n Inbound Webhook** mode) or `curl`:
   ```bash
   curl -X POST http://localhost:5678/webhook/campus-enquiry \
     -H "Content-Type: application/json" \
     -d '{"requester_name":"Aarav Sharma","requester_email":"YOUR_TEST_INBOX","student_program":"B.Tech (UG)","question":"I have 67% attendance in a laboratory course due to hospitalization. Can I get medical condonation?"}'
   ```
2. Open **Tab 2 (Staff HITL Review Queue)** in Streamlit (`http://localhost:8501`), inspect the RAG citations, A2A exchange, and flagged conflicts, and click **Approve & Trigger n8n Email** (or **Reject Ticket** to test rejection).
3. Verify real email arrival in the test inbox via IMAP (not just SMTP node status):
   ```bash
   python scripts/verify_email_receipt.py --ticket-id TKT-XXXXXXXX --wait-seconds 45
   ```
   This saves cryptographic/header proof (`Message-ID`, `Subject`, `Body`) to `evidence/email_receipt_verified.json`.

---

## 7. Running Automated Tests

```bash
pytest -v
```

Tests verify:
- Real PDF ingestion and page/section citation retrieval in ChromaDB.
- Real separate-process A2A AgentCard resolution and JSON-RPC `message/send` exchange using `a2a-sdk`.
- LangGraph state routing for routine auto-approval, conflict escalation + human approval, and missing-evidence escalation + human rejection.
- FastAPI endpoints, SQLite persistence, and n8n workflow JSON integrity.

---

## 8. Evidence Checklist (`evidence/`)

- `evidence/rag_and_a2a_sample.json` — Sample ticket showing RAG `[source, p. X, Section Y]` citations, real A2A exchange trace, and detected circular conflicts.
- `evidence/hitl_decisions.json` — Recorded human approval and rejection audit logs.
- `evidence/n8n_logs/outcomes.jsonl` — Outcomes logged by n8n workflow nodes.
- `evidence/email_receipt_verified.json` — IMAP inbox verification proof showing actual receipt of the human-approved email.

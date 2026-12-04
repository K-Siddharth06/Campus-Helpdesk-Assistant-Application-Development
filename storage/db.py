"""SQLite persistence layer (data/campusos.db) for CAMPUSOS."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from models import utc_now_iso


class CampusDB:
    """Thread-safe SQLite repository for all CAMPUSOS operational and governance tables."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS enquiries (
                    enquiry_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    requester_name TEXT NOT NULL,
                    requester_email TEXT NOT NULL,
                    student_program TEXT NOT NULL,
                    question TEXT NOT NULL,
                    category TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    approval_status TEXT DEFAULT 'PENDING',
                    is_demo INTEGER DEFAULT 0,
                    source_channel TEXT DEFAULT 'streamlit',
                    revision_count INTEGER DEFAULT 0,
                    evidence_sufficient INTEGER DEFAULT 1,
                    conflicts_detected INTEGER DEFAULT 0,
                    draft_answer TEXT DEFAULT '',
                    final_response TEXT DEFAULT '',
                    state_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decision_replay (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    step_number TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS flight_recorder (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    input_json TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS a2a_communication_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    task_id TEXT DEFAULT '',
                    context_id TEXT DEFAULT '',
                    specialist_url TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER DEFAULT 0,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conflict_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    conflict_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    doc_a TEXT NOT NULL,
                    doc_b TEXT NOT NULL,
                    authoritative_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS unanswered_vault (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    max_similarity REAL DEFAULT 0.0,
                    keyword_coverage REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'OPEN',
                    resolution_note TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS email_deliveries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    n8n_execution_id TEXT DEFAULT '',
                    message_id TEXT DEFAULT '',
                    smtp_status TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    verification_detail TEXT DEFAULT '',
                    imap_proof_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    enquiry_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                """
            )
            conn.commit()

    # --- Enquiries ---
    def upsert_enquiry(self, state: dict[str, Any]) -> None:
        now = utc_now_iso()
        enquiry_id = state["enquiry_id"]
        existing = self.get_enquiry(enquiry_id)
        created_at = existing["created_at"] if existing else state.get("created_at", now)
        serialized = json.dumps(state, default=str)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO enquiries (
                    enquiry_id, created_at, updated_at, requester_name, requester_email,
                    student_program, question, category, status, approval_status,
                    is_demo, source_channel, revision_count, evidence_sufficient,
                    conflicts_detected, draft_answer, final_response, state_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(enquiry_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    category = excluded.category,
                    status = excluded.status,
                    approval_status = excluded.approval_status,
                    revision_count = excluded.revision_count,
                    evidence_sufficient = excluded.evidence_sufficient,
                    conflicts_detected = excluded.conflicts_detected,
                    draft_answer = excluded.draft_answer,
                    final_response = excluded.final_response,
                    state_json = excluded.state_json
                """,
                (
                    enquiry_id,
                    created_at,
                    now,
                    state.get("requester_name", ""),
                    state.get("requester_email", ""),
                    state.get("student_program", "General"),
                    state.get("question", ""),
                    state.get("category", ""),
                    state.get("status", "PROCESSING"),
                    state.get("approval_status", "PENDING"),
                    1 if state.get("is_demo") else 0,
                    state.get("source_channel", "streamlit"),
                    int(state.get("revision_count", 0)),
                    1 if state.get("evidence_sufficient", True) else 0,
                    1 if state.get("conflicts_detected", False) else 0,
                    state.get("draft_answer", ""),
                    state.get("final_response", ""),
                    serialized,
                ),
            )
            conn.commit()

    def get_enquiry(self, enquiry_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM enquiries WHERE enquiry_id = ?",
                (enquiry_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["state"] = json.loads(d.pop("state_json"))
        d["is_demo"] = bool(d["is_demo"])
        d["evidence_sufficient"] = bool(d["evidence_sufficient"])
        d["conflicts_detected"] = bool(d["conflicts_detected"])
        return d

    def list_enquiries(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM enquiries WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM enquiries ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["state"] = json.loads(d.pop("state_json"))
            d["is_demo"] = bool(d["is_demo"])
            d["evidence_sufficient"] = bool(d["evidence_sufficient"])
            d["conflicts_detected"] = bool(d["conflicts_detected"])
            results.append(d)
        return results

    # --- Decision Replay (Steps 01-11) ---
    def record_replay_step(
        self,
        enquiry_id: str,
        step_number: str,
        step_name: str,
        status: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decision_replay (enquiry_id, step_number, step_name, status, summary, payload_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    enquiry_id,
                    step_number,
                    step_name,
                    status,
                    summary,
                    json.dumps(payload or {}, default=str),
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def get_replay_steps(self, enquiry_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decision_replay WHERE enquiry_id = ? ORDER BY id ASC",
                (enquiry_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    # --- Agent Flight Recorder ---
    def record_flight(
        self,
        enquiry_id: str,
        agent_name: str,
        stage: str,
        duration_ms: int,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO flight_recorder (enquiry_id, agent_name, stage, duration_ms, input_json, output_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    enquiry_id,
                    agent_name,
                    stage,
                    duration_ms,
                    json.dumps(inputs, default=str),
                    json.dumps(outputs, default=str),
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def list_flight_records(self, enquiry_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if enquiry_id:
                rows = conn.execute(
                    "SELECT * FROM flight_recorder WHERE enquiry_id = ? ORDER BY id DESC LIMIT ?",
                    (enquiry_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM flight_recorder ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["inputs"] = json.loads(d.pop("input_json"))
            d["outputs"] = json.loads(d.pop("output_json"))
            out.append(d)
        return out

    # --- A2A Communication Logs ---
    def record_a2a_log(
        self,
        enquiry_id: str,
        task_id: str,
        context_id: str,
        specialist_url: str,
        status: str,
        duration_ms: int,
        request_payload: dict[str, Any],
        response_payload: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO a2a_communication_logs (
                    enquiry_id, task_id, context_id, specialist_url, status,
                    duration_ms, request_json, response_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    enquiry_id,
                    task_id,
                    context_id,
                    specialist_url,
                    status,
                    duration_ms,
                    json.dumps(request_payload, default=str),
                    json.dumps(response_payload, default=str),
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def list_a2a_logs(self, enquiry_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if enquiry_id:
                rows = conn.execute(
                    "SELECT * FROM a2a_communication_logs WHERE enquiry_id = ? ORDER BY id DESC LIMIT ?",
                    (enquiry_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM a2a_communication_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["request"] = json.loads(d.pop("request_json"))
            d["response"] = json.loads(d.pop("response_json"))
            out.append(d)
        return out

    # --- Conflict Records ---
    def save_conflicts(self, enquiry_id: str, conflicts: list[dict[str, Any]]) -> None:
        if not conflicts:
            return
        with self._connect() as conn:
            for c in conflicts:
                conn.execute(
                    """
                    INSERT INTO conflict_records (
                        enquiry_id, conflict_id, topic, severity, doc_a, doc_b,
                        authoritative_status, payload_json, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        enquiry_id,
                        c.get("conflict_id", "CONF-1"),
                        c.get("topic", ""),
                        c.get("severity", "high"),
                        c.get("doc_a", ""),
                        c.get("doc_b", ""),
                        c.get("authoritative_status", "UNRESOLVED_CONFLICT"),
                        json.dumps(c, default=str),
                        utc_now_iso(),
                    ),
                )
            conn.commit()

    def list_conflicts(self, enquiry_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if enquiry_id:
                rows = conn.execute(
                    "SELECT * FROM conflict_records WHERE enquiry_id = ? ORDER BY id DESC LIMIT ?",
                    (enquiry_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM conflict_records ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def update_conflict_authority(self, record_id: int, authoritative_status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE conflict_records SET authoritative_status = ? WHERE id = ?",
                (authoritative_status, record_id),
            )
            conn.commit()

    # --- Unanswered Questions Vault ---
    def add_unanswered(
        self,
        enquiry_id: str,
        question: str,
        reason: str,
        max_similarity: float,
        keyword_coverage: float,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM unanswered_vault WHERE enquiry_id = ?",
                (enquiry_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE unanswered_vault
                    SET reason = ?, max_similarity = ?, keyword_coverage = ?, updated_at = ?
                    WHERE enquiry_id = ?
                    """,
                    (reason, max_similarity, keyword_coverage, now, enquiry_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO unanswered_vault (
                        enquiry_id, question, reason, max_similarity, keyword_coverage,
                        status, resolution_note, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'OPEN', '', ?, ?)
                    """,
                    (enquiry_id, question, reason, max_similarity, keyword_coverage, now, now),
                )
            conn.commit()

    def list_unanswered(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM unanswered_vault ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_unanswered_status(self, vault_id: int, status: str, resolution_note: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE unanswered_vault SET status = ?, resolution_note = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, resolution_note, utc_now_iso(), vault_id),
            )
            conn.commit()

    # --- Email Deliveries ---
    def get_delivery_by_idempotency(self, idempotency_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM email_deliveries WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["imap_proof"] = json.loads(d.pop("imap_proof_json") or "{}")
        return d

    def upsert_delivery(
        self,
        enquiry_id: str,
        recipient: str,
        subject: str,
        idempotency_key: str,
        n8n_execution_id: str,
        message_id: str,
        smtp_status: str,
        verification_status: str,
        verification_detail: str = "",
        imap_proof: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO email_deliveries (
                    enquiry_id, recipient, subject, idempotency_key, n8n_execution_id,
                    message_id, smtp_status, verification_status, verification_detail,
                    imap_proof_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    n8n_execution_id = excluded.n8n_execution_id,
                    message_id = excluded.message_id,
                    smtp_status = excluded.smtp_status,
                    verification_status = excluded.verification_status,
                    verification_detail = excluded.verification_detail,
                    imap_proof_json = excluded.imap_proof_json,
                    updated_at = excluded.updated_at
                """,
                (
                    enquiry_id,
                    recipient,
                    subject,
                    idempotency_key,
                    n8n_execution_id,
                    message_id,
                    smtp_status,
                    verification_status,
                    verification_detail,
                    json.dumps(imap_proof or {}, default=str),
                    now,
                    now,
                ),
            )
            conn.commit()

    def list_deliveries(self, enquiry_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if enquiry_id:
                rows = conn.execute(
                    "SELECT * FROM email_deliveries WHERE enquiry_id = ? ORDER BY id DESC LIMIT ?",
                    (enquiry_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM email_deliveries ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["imap_proof"] = json.loads(d.pop("imap_proof_json") or "{}")
            out.append(d)
        return out

    # --- Immutable Audit Ledger ---
    def log_audit(
        self,
        enquiry_id: str,
        event_type: str,
        actor: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_ledger (enquiry_id, event_type, actor, details_json, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (enquiry_id, event_type, actor, json.dumps(details or {}, default=str), utc_now_iso()),
            )
            conn.commit()

    def list_audit_ledger(self, enquiry_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if enquiry_id:
                rows = conn.execute(
                    "SELECT * FROM audit_ledger WHERE enquiry_id = ? ORDER BY id DESC LIMIT ?",
                    (enquiry_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_ledger ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json"))
            out.append(d)
        return out

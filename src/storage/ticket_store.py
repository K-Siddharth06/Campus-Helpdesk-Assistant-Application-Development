"""SQLite ticket and audit-trail store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.models import TicketRecord, utc_now_iso


class SQLiteTicketStore:
    """Thread-safe SQLite repository for helpdesk tickets and audit events."""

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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    enquiry_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_ticket(self, record: TicketRecord) -> TicketRecord:
        record.updated_at = utc_now_iso()
        payload = record.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tickets (ticket_id, enquiry_id, status, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    record.ticket_id,
                    record.enquiry_id,
                    record.status,
                    record.created_at,
                    record.updated_at,
                    payload,
                ),
            )
            conn.commit()
        return record

    def get_ticket(self, ticket_id: str) -> TicketRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        if not row:
            return None
        return TicketRecord.model_validate_json(row["payload_json"])

    def list_tickets(self, status: str | None = None) -> list[TicketRecord]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT payload_json FROM tickets WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM tickets ORDER BY created_at DESC"
                ).fetchall()
        return [TicketRecord.model_validate_json(r["payload_json"]) for r in rows]

    def append_audit(self, ticket_id: str, event_type: str, details: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (ticket_id, event_type, timestamp, details_json)
                VALUES (?, ?, ?, ?)
                """,
                (ticket_id, event_type, utc_now_iso(), json.dumps(details)),
            )
            conn.commit()

    def get_audit_logs(self, ticket_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if ticket_id:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE ticket_id = ? ORDER BY id ASC",
                    (ticket_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY id DESC LIMIT 100"
                ).fetchall()
        return [
            {
                "id": r["id"],
                "ticket_id": r["ticket_id"],
                "event_type": r["event_type"],
                "timestamp": r["timestamp"],
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]

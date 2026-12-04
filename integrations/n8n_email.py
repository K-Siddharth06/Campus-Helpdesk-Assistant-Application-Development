"""n8n outbound delivery (with SHA-256 idempotency) and independent IMAP receipt verification."""

from __future__ import annotations

import email
import imaplib
import json
import time
from email.header import decode_header
from pathlib import Path
from typing import Any

import httpx

from config import Settings, get_settings
from models import utc_now_iso
from storage.db import CampusDB
from utils import compute_idempotency_key


def _decode_mime(value: str | None) -> str:
    if not value:
        return ""
    parts = decode_header(value)
    out: list[str] = []
    for chunk, charset in parts:
        if isinstance(chunk, bytes):
            out.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            out.append(chunk)
    return "".join(out)


def _extract_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and "attachment" not in str(part.get("Content-Disposition") or "").lower():
                payload = part.get_payload(decode=True)
                if payload is not None:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        return ""
    payload = msg.get_payload(decode=True)
    if payload is None:
        return str(msg.get_payload() or "")
    return payload.decode(msg.get_content_charset() or "utf-8", errors="replace")


def verify_email_receipt_imap(
    enquiry_id: str,
    message_id: str = "",
    subject_hint: str = "",
    wait_seconds: int = 15,
    poll_interval: int = 3,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Verify real arrival in the target mailbox over IMAP4_SSL (Message-ID, X-CampusOS-Enquiry-ID, or Subject)."""
    cfg = settings or get_settings()
    if not cfg.imap_user or not cfg.imap_password:
        return {
            "verification_status": "Delivery sent – receipt not verified",
            "reason": "IMAP_USER / IMAP_PASSWORD not configured in .env",
            "verified": False,
        }

    deadline = time.time() + max(1, wait_seconds)
    last_error = ""
    search_criteria: list[str] = []
    if message_id:
        clean_mid = message_id.strip().strip("<>")
        search_criteria.append(f'(HEADER Message-ID "{clean_mid}")')
    search_criteria.append(f'(HEADER X-CampusOS-Enquiry-ID "{enquiry_id}")')
    search_criteria.append(f'(SUBJECT "{subject_hint or enquiry_id}")')

    while time.time() <= deadline:
        try:
            with imaplib.IMAP4_SSL(cfg.imap_host, cfg.imap_port) as imap:
                imap.login(cfg.imap_user, cfg.imap_password)
                imap.select("INBOX")
                for criterion in search_criteria:
                    status, data = imap.search(None, criterion)
                    if status == "OK" and data and data[0]:
                        msg_ids = data[0].split()
                        latest_id = msg_ids[-1]
                        fetch_status, msg_data = imap.fetch(latest_id, "(RFC822)")
                        if fetch_status == "OK" and msg_data and isinstance(msg_data[0], tuple):
                            msg = email.message_from_bytes(msg_data[0][1])
                            body = _extract_body(msg)
                            proof = {
                                "verified": True,
                                "verification_status": "VERIFIED",
                                "enquiry_id": enquiry_id,
                                "matched_criterion": criterion,
                                "imap_host": cfg.imap_host,
                                "inbox": cfg.imap_user,
                                "message_id": msg.get("Message-ID", ""),
                                "x_campusos_enquiry_id": msg.get("X-CampusOS-Enquiry-ID", ""),
                                "from": _decode_mime(msg.get("From")),
                                "to": _decode_mime(msg.get("To")),
                                "subject": _decode_mime(msg.get("Subject")),
                                "date": msg.get("Date", ""),
                                "body_preview": body[:1500],
                                "verified_at": utc_now_iso(),
                            }
                            proof_path = cfg.resolve_path("evidence/email_receipt_verified.json")
                            proof_path.parent.mkdir(parents=True, exist_ok=True)
                            proof_path.write_text(json.dumps(proof, indent=2), encoding="utf-8")
                            return proof
        except Exception as exc:
            last_error = str(exc)
        if time.time() < deadline:
            time.sleep(poll_interval)

    return {
        "verified": False,
        "verification_status": "Delivery sent – receipt not verified",
        "reason": last_error or f"No matching message found in INBOX within {wait_seconds}s",
    }


def trigger_n8n_and_deliver(
    state: dict[str, Any],
    db: CampusDB,
    settings: Settings | None = None,
    verify_wait_seconds: int = 12,
) -> dict[str, Any]:
    """Step 10-11: Guard approval_status, enforce SHA-256 idempotency, call n8n, and verify via IMAP."""
    cfg = settings or get_settings()
    enquiry_id = state["enquiry_id"]
    approval_status = state.get("approval_status", "PENDING")

    if approval_status not in {"APPROVED", "EDITED"}:
        raise PermissionError(
            f"Refusing delivery for {enquiry_id}: approval_status is {approval_status!r}, expected APPROVED or EDITED."
        )

    recipient = state.get("requester_email", "").strip()
    final_response = state.get("final_response", "").strip()
    subject = f"[Campus Helpdesk #{enquiry_id}] Response to Your Campus Enquiry"
    idempotency_key = compute_idempotency_key(enquiry_id, recipient, final_response)

    # Idempotency check
    existing = db.get_delivery_by_idempotency(idempotency_key)
    if existing and existing.get("smtp_status") == "SENT":
        db.log_audit(
            enquiry_id,
            "EMAIL_IDEMPOTENCY_BLOCKED",
            "n8n_delivery_guard",
            {"idempotency_key": idempotency_key},
        )
        return {
            "skipped_duplicate": True,
            "idempotency_key": idempotency_key,
            "n8n_execution_id": existing.get("n8n_execution_id", ""),
            "message_id": existing.get("message_id", ""),
            "smtp_status": existing.get("smtp_status", "SENT"),
            "verification_status": existing.get("verification_status", "UNVERIFIED"),
            "verification_detail": "Duplicate delivery prevented by SHA-256 idempotency key.",
        }

    payload = {
        "enquiry_id": enquiry_id,
        "requester_name": state.get("requester_name", "Student"),
        "requester_email": recipient,
        "from_email": cfg.smtp_user or "campusos@example.edu",
        "category": state.get("category", ""),
        "question": state.get("question", ""),
        "approval_status": approval_status,
        "human_approved": True,
        "human_reviewer": state.get("human_reviewer", "Campus Staff"),
        "human_notes": state.get("human_notes", ""),
        "final_response": final_response,
        "citations": state.get("citations", []),
        "conflicts_detected": bool(state.get("conflicts_detected", False)),
        "idempotency_key": idempotency_key,
        "subject": subject,
    }

    n8n_exec_id = ""
    message_id = ""
    smtp_status = "FAILED"
    verification_status = "UNVERIFIED"
    verification_detail = ""
    imap_proof: dict[str, Any] = {}

    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(cfg.n8n_webhook_url, json=payload)
            resp.raise_for_status()
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"raw": resp.text}
        n8n_exec_id = str(body.get("execution_id", ""))
        message_id = str(body.get("message_id", ""))
        smtp_status = str(body.get("smtp_status", "SENT"))

        # Log local n8n delivery artifact
        log_dir = cfg.resolve_path(cfg.n8n_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "outcomes.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"timestamp": utc_now_iso(), **payload, **body}) + "\n")

        # Independent IMAP verification (Step 11)
        imap_res = verify_email_receipt_imap(
            enquiry_id=enquiry_id,
            message_id=message_id,
            subject_hint=enquiry_id,
            wait_seconds=verify_wait_seconds,
            settings=cfg,
        )
        verification_status = imap_res["verification_status"]
        verification_detail = imap_res.get("reason", "Confirmed arrival in INBOX via IMAP")
        imap_proof = imap_res
    except Exception as exc:
        smtp_status = "N8N_UNAVAILABLE"
        verification_status = "Delivery not sent – n8n error"
        verification_detail = str(exc)

    db.upsert_delivery(
        enquiry_id=enquiry_id,
        recipient=recipient,
        subject=subject,
        idempotency_key=idempotency_key,
        n8n_execution_id=n8n_exec_id,
        message_id=message_id,
        smtp_status=smtp_status,
        verification_status=verification_status,
        verification_detail=verification_detail,
        imap_proof=imap_proof,
    )
    db.log_audit(
        enquiry_id,
        "N8N_DELIVERY_ATTEMPT",
        "trigger_n8n_and_deliver",
        {
            "idempotency_key": idempotency_key,
            "n8n_execution_id": n8n_exec_id,
            "message_id": message_id,
            "smtp_status": smtp_status,
            "verification_status": verification_status,
            "verification_detail": verification_detail,
        },
    )
    return {
        "skipped_duplicate": False,
        "idempotency_key": idempotency_key,
        "n8n_execution_id": n8n_exec_id,
        "message_id": message_id,
        "smtp_status": smtp_status,
        "verification_status": verification_status,
        "verification_detail": verification_detail,
        "imap_proof": imap_proof,
    }

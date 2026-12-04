"""Verify real email receipt in the test inbox via IMAP (not just SMTP send-node status)."""

from __future__ import annotations

import argparse
import email
import imaplib
import json
import sys
import time
from email.header import decode_header
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    parts = decode_header(value)
    decoded: list[str] = []
    for chunk, charset in parts:
        if isinstance(chunk, bytes):
            decoded.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(chunk)
    return "".join(decoded)


def _extract_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp.lower():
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


def verify_inbox_receipt(
    ticket_id: str,
    wait_seconds: int = 30,
    poll_interval: int = 3,
    output_file: Path | None = None,
) -> dict:
    settings = get_settings()
    if not settings.imap_user or not settings.imap_password:
        raise RuntimeError(
            "IMAP_USER and IMAP_PASSWORD must be configured in .env to verify email receipt."
        )

    deadline = time.time() + wait_seconds
    last_error = ""

    while time.time() <= deadline:
        try:
            with imaplib.IMAP4_SSL(settings.imap_host, settings.imap_port) as imap:
                imap.login(settings.imap_user, settings.imap_password)
                imap.select("INBOX")
                status, data = imap.search(None, "SUBJECT", f'"{ticket_id}"')
                if status == "OK" and data and data[0]:
                    msg_ids = data[0].split()
                    latest_id = msg_ids[-1]
                    fetch_status, msg_data = imap.fetch(latest_id, "(RFC822)")
                    if fetch_status == "OK" and msg_data and isinstance(msg_data[0], tuple):
                        raw_bytes = msg_data[0][1]
                        msg = email.message_from_bytes(raw_bytes)
                        body = _extract_body(msg)
                        result = {
                            "verified": True,
                            "ticket_id": ticket_id,
                            "imap_host": settings.imap_host,
                            "inbox": settings.imap_user,
                            "message_id": msg.get("Message-ID", ""),
                            "from": _decode_mime_header(msg.get("From")),
                            "to": _decode_mime_header(msg.get("To")),
                            "subject": _decode_mime_header(msg.get("Subject")),
                            "date": msg.get("Date", ""),
                            "body_preview": body[:1500],
                        }
                        if output_file:
                            output_file.parent.mkdir(parents=True, exist_ok=True)
                            output_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
                        return result
        except Exception as exc:
            last_error = str(exc)

        time.sleep(poll_interval)

    raise TimeoutError(
        f"Email for ticket {ticket_id} was not found in IMAP inbox within {wait_seconds}s. "
        f"Last error: {last_error}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify real email receipt in test inbox via IMAP.")
    parser.add_argument("--ticket-id", required=True, help="Ticket ID (e.g., TKT-1234ABCD) to locate in subject.")
    parser.add_argument("--wait-seconds", type=int, default=30, help="Seconds to poll IMAP inbox.")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "evidence" / "email_receipt_verified.json"),
        help="Path to write JSON verification proof.",
    )
    args = parser.parse_args()

    proof = verify_inbox_receipt(
        ticket_id=args.ticket_id,
        wait_seconds=args.wait_seconds,
        output_file=Path(args.output),
    )
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()

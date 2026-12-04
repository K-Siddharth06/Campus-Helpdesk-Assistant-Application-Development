"""CLI wrapper for independent IMAP receipt verification (Step 11)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from integrations.n8n_email import verify_email_receipt_imap  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify real email receipt in target mailbox via IMAP.")
    parser.add_argument("--enquiry-id", required=True, help="Enquiry ID (e.g. ENQ-1234ABCD).")
    parser.add_argument("--message-id", default="", help="Optional Message-ID returned by n8n SMTP node.")
    parser.add_argument("--wait-seconds", type=int, default=30, help="Seconds to poll IMAP INBOX.")
    args = parser.parse_args()

    proof = verify_email_receipt_imap(
        enquiry_id=args.enquiry_id,
        message_id=args.message_id,
        subject_hint=args.enquiry_id,
        wait_seconds=args.wait_seconds,
    )
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()

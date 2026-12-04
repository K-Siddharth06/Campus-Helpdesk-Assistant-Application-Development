"""External integrations package (n8n webhook trigger & IMAP email verification)."""

from integrations.n8n_email import trigger_n8n_and_deliver, verify_email_receipt_imap

__all__ = ["trigger_n8n_and_deliver", "verify_email_receipt_imap"]

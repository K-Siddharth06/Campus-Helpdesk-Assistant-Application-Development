"""Persistence layer for Campus Helpdesk tickets and audit records."""

from src.storage.ticket_store import SQLiteTicketStore

__all__ = ["SQLiteTicketStore"]

"""Shared utilities for JSON extraction, keyword coverage, idempotency, and diffs."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from typing import Any


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "get", "have", "how", "i", "if", "in", "is", "it", "many", "my",
    "of", "on", "or", "the", "to", "what", "when", "where", "which", "who",
    "will", "with", "write", "am", "we", "you", "your", "our", "there", "their",
}


def extract_json_block(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse JSON object from output: {cleaned[:300]}")


def extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def compute_keyword_coverage(query: str, passages_texts: list[str]) -> float:
    """Compute fraction of non-stopword query terms present across retrieved passages."""
    q_terms = extract_keywords(query)
    if not q_terms:
        return 0.0
    combined = " ".join(passages_texts).lower()
    c_terms = extract_keywords(combined)
    hits = sum(1 for t in q_terms if t in c_terms or t in combined)
    return round(hits / len(q_terms), 4)


def compute_idempotency_key(enquiry_id: str, recipient: str, final_response: str) -> str:
    raw = f"{enquiry_id}|{recipient.strip().lower()}|{final_response.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def unified_text_diff(text_a: str, text_b: str, label_a: str = "Policy A", label_b: str = "Policy B") -> str:
    lines_a = text_a.splitlines(keepends=False)
    lines_b = text_b.splitlines(keepends=False)
    return "\n".join(
        difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b, lineterm="")
    )

"""Shared utility helpers for Campus Helpdesk Assistant."""

from __future__ import annotations

import json
import re
from typing import Any


def extract_json_block(raw_text: str) -> dict[str, Any]:
    """Robustly extract the first valid JSON object from an LLM response."""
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

    raise ValueError(f"Could not parse JSON object from model output: {cleaned[:300]}")

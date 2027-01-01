"""PII and secret redaction utilities for observability logs and traces (P0.3)."""

from __future__ import annotations

import re
from typing import Any

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9\-._~+/]+=*"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"sk-[A-Za-z0-9]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+84|0)(?:\d[\s.-]?){8,10}\b"), "[REDACTED_PHONE]"),
)

_SENSITIVE_KEYS = frozenset({"authorization", "api_key", "token", "secret", "password"})


def redact_text(value: str) -> str:
    """Redacts API keys, bearer tokens, emails, and phone numbers from text."""
    result = value
    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def redact_payload(obj: Any) -> Any:
    """Recursively redacts sensitive keys and patterns in structured trace/log payloads."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if k.lower() in _SENSITIVE_KEYS else redact_payload(v))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [redact_payload(item) for item in obj]
    return obj

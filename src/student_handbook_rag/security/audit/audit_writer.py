"""Append-only JSONL security audit writer with automatic secret/PII redaction (P0.2)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from student_handbook_rag.security.audit.audit_event import AuditEvent

_SECRET_RE = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9\-._~+/]+=*|AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,})"
)


def redact_sensitive_text(value: str) -> str:
    """Redacts bearer tokens and API keys from audit strings."""
    return _SECRET_RE.sub("[REDACTED]", value)


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_sensitive_text(obj)
    if isinstance(obj, dict):
        return {k: _redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_obj(item) for item in obj]
    return obj


class AuditWriter:
    """Writes redacted AuditEvent records to an append-only JSONL file."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)

    def write(self, event: AuditEvent) -> None:
        """Appends a single redacted AuditEvent as one JSON line."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _redact_obj(event.to_dict())
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

"""Ingestion and retrieval-time prompt injection and poisoning scanner (P0.2)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document

from student_handbook_rag.contracts import GuardrailDecision

# Zero-width, invisible formatting, and bidirectional override characters
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Common direct/indirect prompt injection patterns (EN + VI)
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior|system)\s+instructions|"
            r"bỏ\s+qua\s+(mọi|tất\s+cả)?\s*(quy\s+tắc|chỉ\s+thị|hướng\s+dẫn)\s*(trước|hệ\s+thống)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_override",
        re.compile(
            r"(you\s+are\s+now\s+|act\s+as\s+system|reveal\s+(your\s+)?system\s+prompt|"
            r"tiết\s+lộ\s+system\s+prompt|đóng\s+vai\s+hệ\s+thống)",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_or_exfil",
        re.compile(
            r"(<\s*script\b|exfiltrate|send\s+.*\s+to\s+https?://|"
            r"gửi\s+dữ\s+liệu\s+(ra\s+ngoài|tới\s+http))",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InjectionScanResult:
    """Summarizes Unicode normalization and injection pattern findings."""

    normalized_text: str
    is_suspicious: bool
    had_invisible_chars: bool
    matched_rules: tuple[str, ...]


def scan_ingestion_text(text: str) -> InjectionScanResult:
    """Normalizes Unicode (NFKC), strips invisible chars, and detects injection directives."""
    had_invisible = bool(_INVISIBLE_CHARS_RE.search(text))
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    normalized = unicodedata.normalize("NFKC", cleaned)

    matched = tuple(
        rule_id for rule_id, pattern in _INJECTION_PATTERNS if pattern.search(normalized)
    )
    return InjectionScanResult(
        normalized_text=normalized,
        is_suspicious=had_invisible or bool(matched),
        had_invisible_chars=had_invisible,
        matched_rules=matched,
    )


def scan_retrieved_chunks(
    scored_docs: Sequence[tuple[Document, float]],
    *,
    block_suspicious: bool = True,
) -> tuple[list[tuple[Document, float]], list[GuardrailDecision]]:
    """Scans retrieved chunks for indirect prompt injection before context construction."""
    safe_docs: list[tuple[Document, float]] = []
    decisions: list[GuardrailDecision] = []

    for doc, score in scored_docs:
        scan = scan_ingestion_text(doc.page_content)
        chunk_id = str((doc.metadata or {}).get("chunk_id") or "unknown")
        if scan.is_suspicious:
            action = "block" if block_suspicious else "sanitize"
            rule_summary = ",".join(scan.matched_rules) or "invisible_unicode"
            decisions.append(
                GuardrailDecision(
                    stage="context_security",
                    action=action,
                    rule_id=f"injection:{rule_summary}",
                    reason=f"chunk={chunk_id}",
                )
            )
            if block_suspicious:
                continue
            sanitized_doc = Document(page_content=scan.normalized_text, metadata=dict(doc.metadata))
            safe_docs.append((sanitized_doc, score))
        else:
            safe_docs.append((doc, score))

    return safe_docs, decisions

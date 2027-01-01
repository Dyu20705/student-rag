"""Observability package for hierarchical RAG tracing, metrics, and redaction (P0.3)."""

from student_handbook_rag.observability.metrics import ObservabilityMetrics
from student_handbook_rag.observability.redaction import redact_payload, redact_text
from student_handbook_rag.observability.tracing import SpanRecord, TraceCollector

__all__ = [
    "ObservabilityMetrics",
    "SpanRecord",
    "TraceCollector",
    "redact_payload",
    "redact_text",
]

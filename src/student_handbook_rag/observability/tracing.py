"""OpenInference-aligned hierarchical span tracing for RAG pipelines (P0.3)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from student_handbook_rag.observability.redaction import redact_payload

OpenInferenceSpanKind = Literal["CHAIN", "RETRIEVER", "RERANKER", "GUARDRAIL", "LLM"]


@dataclass
class SpanRecord:
    """Represents a single stage span in a hierarchical RAG execution trace."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    span_kind: OpenInferenceSpanKind
    start_time_ns: int
    end_time_ns: int = 0
    duration_ms: float = 0.0
    status: Literal["ok", "error"] = "ok"
    error_message: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Returns a redacted, JSON-serializable dictionary representation."""
        return redact_payload(asdict(self))


class TraceCollector:
    """Collects hierarchical spans for a trace without requiring external collector daemons."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self._spans: list[SpanRecord] = []

    @property
    def spans(self) -> tuple[SpanRecord, ...]:
        """Returns recorded spans in start order."""
        return tuple(self._spans)

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        span_kind: OpenInferenceSpanKind = "CHAIN",
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanRecord]:
        """Measures stage duration and records ok/error status automatically."""
        span = SpanRecord(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=parent_span_id,
            name=name,
            span_kind=span_kind,
            start_time_ns=time.perf_counter_ns(),
            attributes=dict(attributes or {}),
        )
        self._spans.append(span)
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.error_message = redact_payload(str(exc))
            raise
        finally:
            span.end_time_ns = time.perf_counter_ns()
            span.duration_ms = (span.end_time_ns - span.start_time_ns) / 1_000_000.0

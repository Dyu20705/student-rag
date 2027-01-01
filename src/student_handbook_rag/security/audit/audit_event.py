"""Immutable security audit event schema (P0.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from student_handbook_rag.contracts import GuardrailDecision, RetrievedCandidate


@dataclass(frozen=True)
class AuditEvent:
    """Links request, actor, authz decision, retrieved chunks, guardrails, and outcome."""

    request_id: str
    trace_id: str
    actor_id: str
    tenant_id: str
    authorization_decision: str
    retrieved_documents: tuple[RetrievedCandidate, ...] = field(default_factory=tuple)
    model_version: str = "unknown"
    prompt_version: str = "v1"
    guardrail_decisions: tuple[GuardrailDecision, ...] = field(default_factory=tuple)
    response_id: str = ""
    outcome: str = "answered"
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dictionary without raw prompt or document text."""
        return asdict(self)

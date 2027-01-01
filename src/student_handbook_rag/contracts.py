"""Shared pipeline contracts for Evaluation, Security, and Observability (P0.0)."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

TrustLevel = Literal["verified_internal", "reviewed", "untrusted", "quarantined"]
ApprovalStatus = Literal["approved", "pending", "quarantined", "revoked"]
ClassificationLevel = Literal["public", "internal", "restricted"]
AuthMethod = Literal["none", "bearer", "mtls"]


def compute_content_sha256(text: str) -> str:
    """Computes a deterministic SHA-256 hex digest for normalized text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SecurityContext:
    """Captures caller identity, tenant boundary, and role entitlements."""

    actor_id: str = "local_operator"
    tenant_id: str = "utc_k67"
    roles: tuple[str, ...] = ("student",)
    auth_method: AuthMethod = "none"

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class TraceContext:
    """Binds a single RAG request to trace, security, and version identifiers."""

    trace_id: str
    request_id: str
    security: SecurityContext
    model_version: str = "unknown"
    prompt_version: str = "v1"
    index_version: str = "v1"

    @classmethod
    def create(
        cls,
        *,
        security: SecurityContext | None = None,
        model_version: str = "unknown",
        prompt_version: str = "v1",
        index_version: str = "v1",
        trace_id: str | None = None,
        request_id: str | None = None,
    ) -> TraceContext:
        """Creates a TraceContext with generated UUID4 identifiers when omitted."""
        return cls(
            trace_id=trace_id or uuid.uuid4().hex,
            request_id=request_id or uuid.uuid4().hex,
            security=security or SecurityContext(),
            model_version=model_version,
            prompt_version=prompt_version,
            index_version=index_version,
        )

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class ChunkSecurityMetadata:
    """Defines provenance, ACL, and approval metadata inherited by every chunk."""

    document_id: str
    revision_id: str
    chunk_id: str
    content_sha256: str
    tenant_id: str = "utc_k67"
    classification: ClassificationLevel = "internal"
    allowed_roles: tuple[str, ...] = ("student",)
    allowed_users: tuple[str, ...] = ()
    approval_status: ApprovalStatus = "approved"
    trust_level: TrustLevel = "verified_internal"
    parser_version: str = "unknown"

    @classmethod
    def from_document_metadata(
        cls,
        metadata: dict[str, Any],
        text: str,
        *,
        default_tenant_id: str = "utc_k67",
    ) -> ChunkSecurityMetadata:
        """Builds ChunkSecurityMetadata from LangChain Document metadata with safe defaults."""
        doc_id = str(metadata.get("document_id") or metadata.get("document") or "unknown")
        rev_id = str(metadata.get("revision_id") or f"{doc_id}:rev1")
        chunk_id = str(metadata.get("chunk_id") or f"{rev_id}:0")
        content_hash = str(metadata.get("content_sha256") or compute_content_sha256(text))
        raw_roles = metadata.get("allowed_roles", ("student",))
        raw_users = metadata.get("allowed_users", ())
        return cls(
            document_id=doc_id,
            revision_id=rev_id,
            chunk_id=chunk_id,
            content_sha256=content_hash,
            tenant_id=str(metadata.get("tenant_id") or default_tenant_id),
            classification=metadata.get("classification", "internal"),
            allowed_roles=tuple(raw_roles)
            if isinstance(raw_roles, (list, tuple))
            else (str(raw_roles),),
            allowed_users=tuple(raw_users)
            if isinstance(raw_users, (list, tuple))
            else (str(raw_users),),
            approval_status=metadata.get("approval_status", "approved"),
            trust_level=metadata.get("trust_level", "verified_internal"),
            parser_version=str(metadata.get("parser_version") or "unknown"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dictionary representation."""
        return {
            "document_id": self.document_id,
            "revision_id": self.revision_id,
            "chunk_id": self.chunk_id,
            "content_sha256": self.content_sha256,
            "tenant_id": self.tenant_id,
            "classification": self.classification,
            "allowed_roles": list(self.allowed_roles),
            "allowed_users": list(self.allowed_users),
            "approval_status": self.approval_status,
            "trust_level": self.trust_level,
            "parser_version": self.parser_version,
        }


@dataclass(frozen=True)
class GuardrailDecision:
    """Records a security or validation policy decision at a pipeline stage."""

    stage: str
    action: Literal["allow", "block", "sanitize", "abstain"]
    rule_id: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class RetrievedCandidate:
    """Captures retrieval provenance, score, rank, and authorization outcome."""

    chunk_id: str
    document_id: str
    revision_id: str
    retrieval_rank: int
    retrieval_score: float
    rerank_score: float | None = None
    acl_allowed: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)

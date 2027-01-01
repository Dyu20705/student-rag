"""Pre-retrieval ACL enforcement, tenant isolation, and cache-key scoping (P0.2)."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document

from student_handbook_rag.contracts import (
    ChunkSecurityMetadata,
    GuardrailDecision,
    SecurityContext,
)


def is_chunk_authorized(
    chunk_meta: ChunkSecurityMetadata,
    security_ctx: SecurityContext,
) -> tuple[bool, str]:
    """Evaluates tenant, approval, trust, and role/user ACLs with fail-closed semantics."""
    if not security_ctx.tenant_id or not chunk_meta.tenant_id:
        return False, "missing_tenant_id"
    if chunk_meta.tenant_id != security_ctx.tenant_id:
        return False, "tenant_mismatch"
    if chunk_meta.approval_status != "approved":
        return False, f"unapproved:{chunk_meta.approval_status}"
    if chunk_meta.trust_level == "quarantined":
        return False, "quarantined_chunk"
    if not chunk_meta.allowed_roles and not chunk_meta.allowed_users:
        return False, "missing_acl_metadata"

    if security_ctx.actor_id in chunk_meta.allowed_users:
        return True, "allowed_user"
    if set(security_ctx.roles) & set(chunk_meta.allowed_roles):
        return True, "allowed_role"
    return False, "role_denied"


def filter_authorized_chunks(
    scored_docs: Sequence[tuple[Document, float]],
    security_ctx: SecurityContext,
    *,
    revoked_revisions: set[str] | None = None,
    require_explicit_acl: bool = False,
) -> tuple[list[tuple[Document, float]], list[GuardrailDecision]]:
    """Filters chunks by ACL, tenant, and revocation before entering LLM context."""
    authorized: list[tuple[Document, float]] = []
    decisions: list[GuardrailDecision] = []
    revoked = revoked_revisions or set()

    for doc, score in scored_docs:
        meta = doc.metadata or {}
        if require_explicit_acl and "allowed_roles" not in meta and "allowed_users" not in meta:
            decisions.append(
                GuardrailDecision(
                    stage="authorization",
                    action="block",
                    rule_id="acl_missing",
                    reason=f"chunk={meta.get('chunk_id', 'unknown')}",
                )
            )
            continue

        chunk_meta = ChunkSecurityMetadata.from_document_metadata(
            meta, doc.page_content, default_tenant_id=security_ctx.tenant_id
        )
        if chunk_meta.revision_id in revoked:
            decisions.append(
                GuardrailDecision(
                    stage="authorization",
                    action="block",
                    rule_id="revision_revoked",
                    reason=f"revision={chunk_meta.revision_id}",
                )
            )
            continue

        allowed, reason = is_chunk_authorized(chunk_meta, security_ctx)
        if allowed:
            authorized.append((doc, score))
        else:
            decisions.append(
                GuardrailDecision(
                    stage="authorization",
                    action="block",
                    rule_id="acl_denied",
                    reason=f"{reason}:chunk={chunk_meta.chunk_id}",
                )
            )

    return authorized, decisions


def build_cache_key(
    normalized_query: str,
    security_ctx: SecurityContext,
    index_version: str,
) -> str:
    """Builds a tenant- and role-isolated cache key to prevent cross-ACL cache leakage."""
    sorted_roles = ",".join(sorted(set(security_ctx.roles)))
    return f"{security_ctx.tenant_id}|{sorted_roles}|{index_version}|{normalized_query}"

"""Security pipeline for RAG: provenance, ACL, injection defense, audit, fail-closed (P0.2)."""

from student_handbook_rag.security.audit.audit_event import AuditEvent
from student_handbook_rag.security.audit.audit_writer import AuditWriter
from student_handbook_rag.security.authorization.access_filter import (
    build_cache_key,
    filter_authorized_chunks,
)
from student_handbook_rag.security.injection.retrieval_scanner import (
    scan_ingestion_text,
    scan_retrieved_chunks,
)
from student_handbook_rag.security.provenance.document_manifest import (
    SignedManifestEntry,
    sign_manifest_entry,
    verify_manifest_entry,
)

__all__ = [
    "AuditEvent",
    "AuditWriter",
    "SignedManifestEntry",
    "build_cache_key",
    "filter_authorized_chunks",
    "scan_ingestion_text",
    "scan_retrieved_chunks",
    "sign_manifest_entry",
    "verify_manifest_entry",
]

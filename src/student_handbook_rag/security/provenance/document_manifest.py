"""HMAC-signed document provenance and integrity verification (P0.2)."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass

from student_handbook_rag.contracts import ApprovalStatus, TrustLevel


@dataclass(frozen=True)
class SignedManifestEntry:
    """Represents a provenance record protected by SHA-256 content hash and HMAC."""

    document_id: str
    revision_id: str
    source_uri: str
    source_owner: str
    uploaded_by: str
    ingestion_timestamp: str
    content_sha256: str
    parser_version: str
    approval_status: ApprovalStatus
    trust_level: TrustLevel
    hmac_sha256: str = ""

    def canonical_payload(self) -> str:
        """Returns deterministic JSON payload excluding the HMAC signature."""
        data = asdict(self)
        data.pop("hmac_sha256", None)
        return json.dumps(data, sort_keys=True, ensure_ascii=False)


def sign_manifest_entry(entry: SignedManifestEntry, secret_key: str) -> SignedManifestEntry:
    """Signs a manifest entry using HMAC-SHA256."""
    if not secret_key:
        raise ValueError("Signing secret_key must not be empty")
    sig = hmac.new(
        secret_key.encode("utf-8"),
        entry.canonical_payload().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return SignedManifestEntry(
        document_id=entry.document_id,
        revision_id=entry.revision_id,
        source_uri=entry.source_uri,
        source_owner=entry.source_owner,
        uploaded_by=entry.uploaded_by,
        ingestion_timestamp=entry.ingestion_timestamp,
        content_sha256=entry.content_sha256,
        parser_version=entry.parser_version,
        approval_status=entry.approval_status,
        trust_level=entry.trust_level,
        hmac_sha256=sig,
    )


def verify_manifest_entry(
    entry: SignedManifestEntry,
    secret_key: str,
    *,
    actual_content_sha256: str | None = None,
) -> tuple[bool, str]:
    """Verifies HMAC signature, approval status, and optional content hash (fail-closed)."""
    if not secret_key or not entry.hmac_sha256:
        return False, "missing_signature_or_key"
    expected_sig = hmac.new(
        secret_key.encode("utf-8"),
        entry.canonical_payload().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(entry.hmac_sha256, expected_sig):
        return False, "hmac_mismatch"
    if entry.approval_status != "approved":
        return False, f"unapproved_status:{entry.approval_status}"
    if entry.trust_level == "quarantined":
        return False, "quarantined_trust_level"
    if actual_content_sha256 is not None and not hmac.compare_digest(
        entry.content_sha256, actual_content_sha256
    ):
        return False, "content_hash_mismatch"
    return True, "ok"

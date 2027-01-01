"""Typed metadata, provenance, validation, and deduplication models for document ingestion."""

from dataclasses import asdict, dataclass, field
from typing import Literal

from student_handbook_rag.contracts import ApprovalStatus, ClassificationLevel, TrustLevel

SCHEMA_VERSION = "2.1.0"

ExtractionStatus = Literal["ok", "partial_no_text", "no_selectable_text"]
RevisionStatus = Literal["current", "superseded", "withdrawn", "unknown"]
DedupClassification = Literal[
    "exact_duplicate",
    "normalized_duplicate",
    "distinct_revision",
    "uncertain",
]


class IngestionValidationError(ValueError):
    """Signals that source file validation failed (missing, bad signature, size, encoding)."""


class IngestionExtractionError(RuntimeError):
    """Signals that text extraction failed on a validated source file."""


@dataclass(frozen=True)
class SourceFileInfo:
    """Captures validated source file identity, signature checks, and extraction status."""

    source_id: str
    source_filename: str
    source_format: Literal["pdf", "txt"]
    source_sha256: str
    file_size_bytes: int
    page_count: int
    is_encrypted: bool = False
    empty_text_pages: tuple[int, ...] = ()
    extraction_status: ExtractionStatus = "ok"

    def to_dict(self) -> dict:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class DocumentRevision:
    """Separates logical document identity from a specific source revision."""

    document_id: str
    revision_id: str
    version_label: str | None = None
    status: RevisionStatus = "unknown"
    supersedes_revision_id: str | None = None
    title: str | None = None
    document_type: str | None = None
    language: str = "vi"
    issuer: str | None = None
    target_cohort: str | None = None
    academic_year: str | None = None
    tenant_id: str = "utc_k67"
    classification: ClassificationLevel = "internal"
    allowed_roles: tuple[str, ...] = ("student",)
    approval_status: ApprovalStatus = "approved"
    trust_level: TrustLevel = "verified_internal"

    def to_dict(self) -> dict:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class DeduplicationReport:
    """Summarizes exact and normalized duplicate checks between revisions or chunks."""

    classification: DedupClassification
    exact_source_match: bool
    normalized_content_match: bool
    raw_chunks: int = 0
    unique_chunks: int = 0
    duplicates_removed: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        """Returns a JSON-serializable dictionary representation."""
        return asdict(self)

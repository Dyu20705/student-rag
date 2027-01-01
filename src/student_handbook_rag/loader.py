"""Document ingestion and chunking for Student Handbook RAG.
Supports PDF (sotaysvk67.pdf) and plain text (.txt) with page-level extraction,
hierarchical structure tracking, metadata enrichment, deduplication, and versioning.
"""

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from student_handbook_rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    PROJECT_ROOT,
    RAW_DATA_PATH,
)
from student_handbook_rag.ingestion_models import (
    SCHEMA_VERSION,
    DeduplicationReport,
    IngestionExtractionError,
    IngestionValidationError,
    SourceFileInfo,
)

INGESTION_VERSION = SCHEMA_VERSION
MAX_INGEST_FILE_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 1000

_STSV_FOOTER_BEFORE_RE = re.compile(r"(?i)\bSTSV\s*\*\s*(\d+)\b")
_STSV_FOOTER_AFTER_RE = re.compile(r"(?i)\b(\d+)\s*\*\s*STSV\b")
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*•]|[a-zđ]\)|[0-9]+\.)\s+", re.IGNORECASE)

_PART_RE = re.compile(r"^\s*(PHẦN\s+[0-9IVX]+(?:\.[0-9]+)?[:.]?\s*[^\n]+)", re.IGNORECASE)
_CHAPTER_RE = re.compile(r"^\s*(Chương\s+[IVXLCDM0-9]+(?:[:.]?\s*[^\n]*)?)", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"^\s*(Điều\s+[0-9]+[:.]?\s*[^\n]+)", re.IGNORECASE)
_ROMAN_UPPER_RE = re.compile(r"^\s*([IVXLCDM]+\.\s+[A-ZÀ-Ỹ0-9\s,:-]{3,}[^\n]*)")
_NUM_UPPER_RE = re.compile(r"^\s*([0-9]+\.\s+[A-ZÀ-Ỹ][A-ZÀ-Ỹ0-9\s,:-]{2,}[^\n]*)")


@dataclass
class _StructureState:
    """Tracks hierarchical document headings across pages and chunks."""

    part: str = ""
    chapter: str = ""
    article: str = ""
    section: str = "Mở đầu"

    def section_path(self) -> str:
        """Builds a compact breadcrumb path from active hierarchy levels."""
        parts = [p for p in (self.part, self.chapter, self.article) if p]
        if not parts and self.section:
            return self.section
        return " > ".join(parts)

    def update_from_text(self, text: str) -> None:
        """Scans lines in text and updates active part/chapter/article/section."""
        lines = text.split("\n")
        for idx, raw_line in enumerate(lines):
            line = raw_line.strip()
            if not line:
                continue
            self._update_from_line(line, lines, idx)

    def _update_from_line(self, line: str, lines: list[str], idx: int) -> None:
        if m := _PART_RE.match(line):
            self.part = m.group(1).strip()
            self.chapter = ""
            self.article = ""
            self.section = self.part
            return
        if m := _CHAPTER_RE.match(line):
            chapter_heading = m.group(1).strip()
            # Join next-line uppercase chapter title when the chapter header sits alone.
            if ":" not in chapter_heading and "." not in chapter_heading and idx + 1 < len(lines):
                next_line = lines[idx + 1].strip()
                if next_line and next_line == next_line.upper() and len(next_line) >= 3:
                    chapter_heading = f"{chapter_heading}: {next_line}"
            self.chapter = chapter_heading
            self.article = ""
            self.section = self.chapter
            return
        if m := _ARTICLE_RE.match(line):
            self.article = m.group(1).strip()
            self.section = self.article
            return
        for pat in (_ROMAN_UPPER_RE, _NUM_UPPER_RE):
            if m := pat.match(line):
                heading = m.group(1).strip()
                if heading == heading.upper():
                    self.section = heading
                return


def compute_content_hash(text: str) -> str:
    """Computes SHA-256 hex digest of whitespace-normalized text for deduplication."""
    normalized = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_parser_config_hash(
    parser_name: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> str:
    """Computes a stable fingerprint for parser and chunking configuration."""
    payload = json.dumps(
        {
            "ingestion_version": INGESTION_VERSION,
            "parser_name": parser_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def extract_printed_page_label(text: str) -> str:
    """Extracts printed page label from running handbook footers when present."""
    if not text:
        return ""
    if match := _STSV_FOOTER_BEFORE_RE.search(text):
        return match.group(1)
    if match := _STSV_FOOTER_AFTER_RE.search(text):
        return match.group(1)
    return ""


def detect_block_type(text: str) -> str:
    """Classifies a chunk as heading, list, table_like, or paragraph."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return "paragraph"
    if len(lines) == 1 and detect_section_heading(lines[0]):
        return "heading"
    list_lines = sum(1 for line in lines if _LIST_LINE_RE.match(line))
    if list_lines >= max(2, len(lines) // 2):
        return "list"
    pipe_or_tab = sum(1 for line in lines if "|" in line or "\t" in line)
    if pipe_or_tab >= 2:
        return "table_like"
    return "paragraph"


def _validate_pdf_source(
    path: Path, file_path: str, raw_bytes: bytes, source_sha256: str, size_bytes: int
) -> SourceFileInfo:
    if not raw_bytes.startswith(b"%PDF-"):
        raise IngestionValidationError(f"Invalid PDF signature (missing %PDF-): {file_path}")
    try:
        import pypdf

        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted:
            raise IngestionValidationError(f"Encrypted PDF is not supported: {file_path}")
        page_count = len(reader.pages)
    except IngestionValidationError:
        raise
    except Exception as exc:
        raise IngestionExtractionError(
            f"Failed to parse PDF structure for {file_path}: {exc}"
        ) from exc

    if page_count <= 0 or page_count > MAX_PDF_PAGES:
        raise IngestionValidationError(
            f"PDF page count {page_count} out of allowed bounds (1..{MAX_PDF_PAGES})"
        )
    return SourceFileInfo(
        source_id=f"src_{source_sha256[:12]}",
        source_filename=path.name,
        source_format="pdf",
        source_sha256=source_sha256,
        file_size_bytes=size_bytes,
        page_count=page_count,
    )


def _validate_txt_source(
    path: Path, file_path: str, raw_bytes: bytes, source_sha256: str, size_bytes: int
) -> SourceFileInfo:
    if raw_bytes.startswith(b"%PDF-") or b"\x00" in raw_bytes:
        raise IngestionValidationError(f"Binary content is not valid UTF-8 text: {file_path}")
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IngestionValidationError(f"TXT file is not valid UTF-8 ({file_path}): {exc}") from exc
    if not decoded.strip():
        raise IngestionValidationError(f"TXT file contains only whitespace: {file_path}")
    page_count = len(decoded.split("\x0c")) if "\x0c" in decoded else 1
    return SourceFileInfo(
        source_id=f"src_{source_sha256[:12]}",
        source_filename=path.name,
        source_format="txt",
        source_sha256=source_sha256,
        file_size_bytes=size_bytes,
        page_count=page_count,
    )


def validate_source_file(file_path: str) -> SourceFileInfo:
    """Validates existence, size, signature/MIME, encoding, and PDF readability."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Handbook file not found at: {file_path}")
    if not path.is_file():
        raise IngestionValidationError(f"Source path is not a regular file: {file_path}")

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise IngestionValidationError(f"Source file is empty: {file_path}")
    if size_bytes > MAX_INGEST_FILE_BYTES:
        raise IngestionValidationError(
            f"Source file exceeds max allowed size ({size_bytes} > {MAX_INGEST_FILE_BYTES})"
        )

    ext = path.suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise IngestionValidationError("Only .pdf and .txt sources are supported")

    raw_bytes = path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if ext == ".pdf":
        return _validate_pdf_source(path, file_path, raw_bytes, source_sha256, size_bytes)
    return _validate_txt_source(path, file_path, raw_bytes, source_sha256, size_bytes)


def resolve_data_path(filename: str = RAW_DATA_PATH) -> str:
    """Resolves data file path against project root and standard directories."""
    if os.path.exists(filename):
        return os.path.abspath(filename)

    # Never silently substitute a different handbook for a missing requested file.
    candidates = [os.path.join(str(PROJECT_ROOT), filename)]
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return filename


def clean_page_text(text: str) -> str:
    """Cleans extracted page text by removing recurring headers/footers and excess whitespace.

    Examples of footers in UTC handbook:
        '8 * STSV', 'STSV * 29', '0 * STSV'
    """
    if not text:
        return ""

    # Remove running footer patterns: e.g., 'STSV * 5', '5 * STSV', 'STSV * 29'
    text = re.sub(r"(?i)\bSTSV\s*\*\s*\d+\b", "", text)
    text = re.sub(r"(?i)\b\d+\s*\*\s*STSV\b", "", text)

    # Normalize whitespace
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def detect_section_heading(text: str) -> str | None:
    """Detects the first structural heading in text while ignoring lowercase clauses."""
    for line in text.split("\n"):
        line_clean = line.strip()
        if not line_clean:
            continue
        for pat in (_PART_RE, _CHAPTER_RE, _ARTICLE_RE):
            if match := pat.match(line_clean):
                return match.group(1).strip()
        for pat in (_ROMAN_UPPER_RE, _NUM_UPPER_RE):
            if match := pat.match(line_clean):
                heading = match.group(1).strip()
                if heading == heading.upper():
                    return heading
    return None


def _extract_pdf_pages_text(file_path: str) -> tuple[list[str], str]:
    """Extracts raw text of each page from PDF using pypdf, falling back to pdftotext."""
    try:
        import pypdf

        reader = pypdf.PdfReader(file_path)
        pages_text = [page.extract_text() or "" for page in reader.pages]
        if any(t.strip() for t in pages_text):
            return pages_text, "pypdf"
    except Exception as e:
        print(f"[PDF Loader] pypdf failed or unavailable ({e}), attempting pdftotext fallback...")

    try:
        output = subprocess.check_output(
            ["pdftotext", file_path, "-"], text=True, encoding="utf-8", timeout=60
        )
        return output.split("\x0c"), "pdftotext"
    except Exception as e:
        raise IngestionExtractionError(
            f"Could not load PDF {file_path} using pypdf or pdftotext: {e}"
        ) from e


def _build_page_document(
    *,
    content: str,
    file_path: str,
    doc_name: str,
    source_sha256: str,
    source_type: str,
    parser_name: str,
    config_hash: str,
    extraction_status: str,
    warning_msg: str,
    page_index: int,
    printed_label: str,
    book_page: int,
    state: _StructureState,
) -> Document:
    page_num = page_index + 1
    return Document(
        page_content=content,
        metadata={
            "source": file_path,
            "document": doc_name,
            "document_id": f"doc_{source_sha256[:12]}",
            "revision_id": f"rev_{source_sha256[:12]}",
            "extraction_id": f"ext_{source_sha256[:8]}_{config_hash[:8]}",
            "source_type": source_type,
            "source_sha256": source_sha256,
            "parser_name": parser_name,
            "parser_version": INGESTION_VERSION,
            "parser_config_hash": config_hash,
            "ingestion_version": INGESTION_VERSION,
            "extraction_status": extraction_status,
            "extraction_warnings": warning_msg,
            "pdf_page_index": page_index,
            "pdf_page_number": page_num,
            "printed_page_label": printed_label,
            "page": page_num,
            "book_page": book_page,
            "part": state.part,
            "chapter": state.chapter,
            "article": state.article,
            "section": state.section,
            "section_path": state.section_path(),
        },
    )


def load_pdf_pages(file_path: str, source_info: SourceFileInfo | None = None) -> list[Document]:
    """Extracts pages from PDF and attaches hierarchical structure and provenance metadata."""
    info = source_info or validate_source_file(file_path)
    raw_pages, parser_name = _extract_pdf_pages_text(file_path)
    if not any((p or "").strip() for p in raw_pages):
        raise IngestionExtractionError(
            f"PDF contains no selectable text (scanned/image-only): {file_path}"
        )

    empty_pages = [idx + 1 for idx, raw in enumerate(raw_pages) if not (raw or "").strip()]
    extraction_status = "partial_no_text" if empty_pages else "ok"
    warning_msg = (
        f"{len(empty_pages)} page(s) had no selectable text: {empty_pages}" if empty_pages else ""
    )

    config_hash = compute_parser_config_hash(parser_name)
    doc_name = os.path.basename(file_path)
    state = _StructureState(section="Mở đầu")
    documents: list[Document] = []

    for idx, raw_text in enumerate(raw_pages):
        printed_label = extract_printed_page_label(raw_text)
        cleaned = clean_page_text(raw_text)
        if not cleaned:
            continue
        state.update_from_text(cleaned)
        documents.append(
            _build_page_document(
                content=cleaned,
                file_path=file_path,
                doc_name=doc_name,
                source_sha256=info.source_sha256,
                source_type="pdf",
                parser_name=parser_name,
                config_hash=config_hash,
                extraction_status=extraction_status,
                warning_msg=warning_msg,
                page_index=idx,
                printed_label=printed_label,
                book_page=int(printed_label) if printed_label.isdigit() else 0,
                state=state,
            )
        )
    return documents


def load_txt_pages(file_path: str, source_info: SourceFileInfo | None = None) -> list[Document]:
    """Loads a UTF-8 text file, splitting on form-feed if present and tracking headings."""
    info = source_info or validate_source_file(file_path)
    raw_text = Path(file_path).read_text(encoding="utf-8")
    config_hash = compute_parser_config_hash("utf8_txt")
    doc_name = os.path.basename(file_path)
    state = _StructureState(section="Chung")

    raw_pages = raw_text.split("\x0c") if "\x0c" in raw_text else [raw_text]
    documents: list[Document] = []
    for idx, page_text in enumerate(raw_pages):
        content = page_text.strip() if "\x0c" in raw_text else page_text
        if not content.strip():
            continue
        page_num = idx + 1
        state.update_from_text(content)
        documents.append(
            _build_page_document(
                content=content,
                file_path=file_path,
                doc_name=doc_name,
                source_sha256=info.source_sha256,
                source_type="txt",
                parser_name="utf8_txt",
                config_hash=config_hash,
                extraction_status="ok",
                warning_msg="",
                page_index=idx,
                printed_label=str(page_num),
                book_page=page_num,
                state=state,
            )
        )
    return documents


def ragload(filename: str = RAW_DATA_PATH) -> list[Document]:
    """Loads and validates handbook documents from .pdf or .txt with provenance metadata."""
    resolved_path = resolve_data_path(filename)
    info = validate_source_file(resolved_path)

    if info.source_format == "pdf":
        return load_pdf_pages(resolved_path, source_info=info)
    return load_txt_pages(resolved_path, source_info=info)


def ragchunking(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    *,
    deduplicate: bool = True,
) -> list[Document]:
    """Splits documents into structure-aware, deduplicated, versioned chunks."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\nPHẦN ",
            "\nChương ",
            "\nĐiều ",
            "\n\n",
            "\n",
            ". ",
            "; ",
            " ",
            "",
        ],
    )
    raw_chunks = splitter.split_documents(documents)

    final_chunks: list[Document] = []
    seen_hashes: set[str] = set()
    active_doc = ""
    state = _StructureState()

    for chunk in raw_chunks:
        text = chunk.page_content
        if not text.strip():
            continue

        content_hash = compute_content_hash(text)
        if deduplicate and content_hash in seen_hashes:
            continue
        seen_hashes.add(content_hash)

        doc_name = chunk.metadata.get("document", "doc")
        if doc_name != active_doc:
            active_doc = doc_name
            state = _StructureState(
                part=chunk.metadata.get("part", ""),
                chapter=chunk.metadata.get("chapter", ""),
                article=chunk.metadata.get("article", ""),
                section=chunk.metadata.get("section", "Mở đầu"),
            )
        state.update_from_text(text)

        idx = len(final_chunks)
        page = chunk.metadata.get("page", 1)
        chunk_id = f"{doc_name}_p{page}_c{idx:04d}"

        metadata = {
            **chunk.metadata,
            "chunk_id": chunk_id,
            "chunk_index": idx,
            "block_type": detect_block_type(text),
            "content_hash": content_hash,
            "char_count": len(text),
            "word_count": len(text.split()),
            "ingestion_version": chunk.metadata.get("ingestion_version", INGESTION_VERSION),
            "part": state.part,
            "chapter": state.chapter,
            "article": state.article,
            "section": state.section,
            "section_path": state.section_path(),
        }
        final_chunks.append(Document(page_content=text, metadata=metadata))

    return final_chunks


def classify_revision_pair(
    docs_a: list[Document],
    docs_b: list[Document],
) -> DeduplicationReport:
    """Classifies two document revisions as exact, normalized, or distinct without merging."""
    sha_a = docs_a[0].metadata.get("source_sha256", "") if docs_a else ""
    sha_b = docs_b[0].metadata.get("source_sha256", "") if docs_b else ""
    exact_match = bool(sha_a and sha_b and sha_a == sha_b)

    norm_a = compute_content_hash("\n".join(d.page_content for d in docs_a))
    norm_b = compute_content_hash("\n".join(d.page_content for d in docs_b))
    norm_match = bool(docs_a and docs_b and norm_a == norm_b)

    if exact_match:
        classification = "exact_duplicate"
    elif norm_match:
        classification = "normalized_duplicate"
    else:
        classification = "distinct_revision"

    return DeduplicationReport(
        classification=classification,
        exact_source_match=exact_match,
        normalized_content_match=norm_match,
        notes=("Revisions are never auto-deleted based on content similarity.",),
    )

"""Structure-aware hierarchical, parent-child, and adaptive chunking for RAG.

Provides multiple chunking strategies behind a unified interface while preserving
the baseline Fixed/Recursive splitter for paired evaluation:
- baseline: existing RecursiveCharacterTextSplitter(600, 100)
- recursive_paragraph: paragraph-grouping splitter
- hierarchical: structure-aware single-level chunking (headings, lists, tables)
- parent_child: two-level hierarchy (parent sections + child retrieval units)
- adaptive: document-profile-driven strategy selection + 5 intrinsic metrics
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.documents import Document

from student_handbook_rag.config import CHUNK_OVERLAP, CHUNK_SIZE
from student_handbook_rag.loader import (
    INGESTION_VERSION,
    _StructureState,
    compute_content_hash,
    detect_block_type,
    detect_section_heading,
    ragchunking,
)

ChunkStrategy = Literal[
    "baseline",
    "recursive_paragraph",
    "hierarchical",
    "parent_child",
    "adaptive",
]

DEFAULT_CHILD_SIZE = 450
DEFAULT_CHILD_OVERLAP = 60
DEFAULT_PARENT_SIZE = 1600
MAX_PARENT_SIZE = 2200

_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]|[a-zđ]\)|[0-9]+[.)])\s+", re.IGNORECASE)
_DANGLING_REF_RE = re.compile(
    r"(?:như\s+trên|như\s+sau|dưới\s+đây|trên\s+đây|theo\s+bảng\s+(?:trên|dưới)|"
    r"as\s+follows|see\s+above|see\s+below)\s*[:.]?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DocumentProfile:
    """Summarizes structural characteristics of a document collection for adaptive routing."""

    total_chars: int
    page_count: int
    heading_count: int
    heading_density_per_1k: float
    list_line_ratio: float
    table_line_ratio: float
    source_format: str


@dataclass(frozen=True)
class IntrinsicChunkMetrics:
    """Captures five intrinsic chunk quality metrics inspired by Adaptive Chunking (LREC 2026)."""

    block_integrity: float
    size_compliance: float
    intrachunk_cohesion: float
    document_contextual_coherence: float
    references_completeness: float
    composite_score: float


@dataclass
class ChunkingResult:
    """Holds child retrieval chunks, optional parent chunks, and strategy metadata."""

    child_chunks: list[Document]
    parent_chunks: list[Document] = field(default_factory=list)
    strategy: str = "baseline"
    profile: DocumentProfile | None = None


def estimate_tokens(text: str) -> int:
    """Estimates token count for Vietnamese/English text without external tokenizers."""
    if not text:
        return 0
    # Vietnamese subword tokenization averages ~1.4 tokens per whitespace word,
    # or ~1 token per 3.5 characters; taking the max avoids underestimating.
    words = len(text.split())
    chars = len(text)
    return max(1, int(math.ceil(max(words * 1.4, chars / 3.5))))


def profile_documents(documents: list[Document]) -> DocumentProfile:
    """Analyzes structural density, list/table ratio, and size across input documents."""
    if not documents:
        return DocumentProfile(
            total_chars=0,
            page_count=0,
            heading_count=0,
            heading_density_per_1k=0.0,
            list_line_ratio=0.0,
            table_line_ratio=0.0,
            source_format="unknown",
        )

    total_chars = 0
    heading_count = 0
    total_lines = 0
    list_lines = 0
    table_lines = 0

    for doc in documents:
        text = doc.page_content or ""
        total_chars += len(text)
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            total_lines += 1
            if detect_section_heading(line) or _MARKDOWN_HEADING_RE.match(line):
                heading_count += 1
            if _LIST_ITEM_RE.match(line):
                list_lines += 1
            if "|" in line or "\t" in line:
                table_lines += 1

    density = (heading_count / max(1, total_chars)) * 1000.0
    source_format = str(documents[0].metadata.get("source_type", "unknown"))
    return DocumentProfile(
        total_chars=total_chars,
        page_count=len(documents),
        heading_count=heading_count,
        heading_density_per_1k=round(density, 4),
        list_line_ratio=round(list_lines / max(1, total_lines), 4),
        table_line_ratio=round(table_lines / max(1, total_lines), 4),
        source_format=source_format,
    )


def select_adaptive_strategy(documents: list[Document]) -> tuple[ChunkStrategy, DocumentProfile]:
    """Selects the optimal chunking strategy based on document structure profile."""
    profile = profile_documents(documents)
    if profile.total_chars == 0:
        return "hierarchical", profile
    if profile.total_chars < 1800 and profile.heading_count <= 2:
        return "hierarchical", profile
    if profile.heading_density_per_1k >= 0.35 or profile.list_line_ratio >= 0.08:
        return "parent_child", profile
    return "recursive_paragraph", profile


def _split_into_structural_blocks(text: str) -> list[tuple[str, str, int, int]]:
    """Splits page text into (block_text, element_type, char_start, char_end) tuples.

    Preserves headings, list groups, table-like blocks, and paragraphs without
    splitting inside individual list items or table rows.
    """
    if not text or not text.strip():
        return []

    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, str, int, int]] = []
    buf: list[str] = []
    buf_type = "paragraph"
    buf_start = 0
    cursor = 0

    def flush(end_pos: int) -> None:
        nonlocal buf, buf_type, buf_start
        raw = "".join(buf)
        stripped = raw.strip()
        if stripped:
            leading_ws = len(raw) - len(raw.lstrip())
            trailing_ws = len(raw) - len(raw.rstrip())
            blocks.append((stripped, buf_type, buf_start + leading_ws, end_pos - trailing_ws))
        buf = []

    for raw_line in lines:
        line_len = len(raw_line)
        line = raw_line.strip()

        if not line:
            if buf:
                flush(cursor)
            cursor += line_len
            buf_start = cursor
            continue

        is_heading = bool(detect_section_heading(line) or _MARKDOWN_HEADING_RE.match(line))
        is_list = bool(_LIST_ITEM_RE.match(line))
        is_table = "|" in line or "\t" in line

        if is_heading:
            if buf:
                flush(cursor)
            buf = [raw_line]
            buf_type = "heading"
            buf_start = cursor
            flush(cursor + line_len)
            cursor += line_len
            buf_start = cursor
            continue

        line_type = "table_like" if is_table else ("list" if is_list else "paragraph")
        if not buf:
            buf = [raw_line]
            buf_type = line_type
            buf_start = cursor
        elif line_type == buf_type or (buf_type == "list" and not is_table):
            # Keep continuation lines attached to an active list item.
            buf.append(raw_line)
        else:
            flush(cursor)
            buf = [raw_line]
            buf_type = line_type
            buf_start = cursor

        cursor += line_len

    if buf:
        flush(cursor)
    return blocks


def _split_oversized_block(
    block_text: str,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    """Splits an oversized block on sentence or whitespace boundaries."""
    if len(block_text) <= max_chars:
        return [block_text]

    sentences = re.split(r"(?<=[.!?;])\s+|\n+", block_text)
    pieces: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(sent):
                pieces.append(sent[start : start + max_chars].strip())
                start += step
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            current = (
                f"{tail} {sent}".strip()
                if tail and len(tail) + len(sent) + 1 <= max_chars
                else sent
            )

    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def _group_blocks_into_chunks(
    blocks: list[tuple[str, str, int, int]],
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, str, int, int]]:
    """Groups adjacent structural blocks up to max_chars while keeping headings attached."""
    grouped: list[tuple[str, str, int, int]] = []
    current_texts: list[str] = []
    current_types: list[str] = []
    current_start = 0
    current_end = 0

    def flush_group() -> None:
        nonlocal current_texts, current_types, current_start, current_end
        if not current_texts:
            return
        combined = "\n".join(current_texts).strip()
        unique_types = {t for t in current_types if t != "heading"}
        if len(unique_types) == 1:
            elem_type = next(iter(unique_types))
        elif unique_types:
            elem_type = "mixed"
        else:
            elem_type = "heading"
        grouped.append((combined, elem_type, current_start, current_end))
        current_texts = []
        current_types = []

    for block_text, elem_type, b_start, b_end in blocks:
        # Start a new chunk before a major heading when the buffer already has body text.
        if elem_type == "heading" and current_texts and any(t != "heading" for t in current_types):
            flush_group()

        if len(block_text) > max_chars:
            if current_texts:
                flush_group()
            for part in _split_oversized_block(block_text, max_chars, overlap_chars):
                grouped.append((part, elem_type, b_start, b_end))
            continue

        joined_len = sum(len(t) for t in current_texts) + len(current_texts) + len(block_text)
        if not current_texts:
            current_texts = [block_text]
            current_types = [elem_type]
            current_start = b_start
            current_end = b_end
        elif joined_len <= max_chars:
            current_texts.append(block_text)
            current_types.append(elem_type)
            current_end = b_end
        else:
            flush_group()
            current_texts = [block_text]
            current_types = [elem_type]
            current_start = b_start
            current_end = b_end

    flush_group()
    return grouped


def _build_chunk_metadata(
    base_meta: dict,
    *,
    chunk_id: str,
    chunk_index: int,
    text: str,
    state: _StructureState,
    chunk_level: str,
    parent_id: str,
    child_ids: list[str],
    element_type: str,
    char_start: int,
    char_end: int,
    strategy: str,
) -> dict:
    """Constructs Chroma-safe metadata for a parent or child chunk."""
    return {
        **base_meta,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "chunk_level": chunk_level,
        "parent_id": parent_id,
        "child_ids": ",".join(child_ids),
        "element_type": element_type,
        "block_type": detect_block_type(text),
        "content_hash": compute_content_hash(text),
        "char_count": len(text),
        "word_count": len(text.split()),
        "token_estimate": estimate_tokens(text),
        "char_start": char_start,
        "char_end": char_end,
        "chunk_strategy": strategy,
        "ingestion_version": base_meta.get("ingestion_version", INGESTION_VERSION),
        "part": state.part,
        "chapter": state.chapter,
        "article": state.article,
        "section": state.section,
        "section_path": state.section_path(),
    }


def _chunk_recursive_paragraph(
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
    deduplicate: bool,
) -> list[Document]:
    """Groups paragraphs into bounded chunks without splitting inside paragraphs."""
    chunks: list[Document] = []
    seen_hashes: set[str] = set()
    active_doc = ""
    state = _StructureState()

    for doc in documents:
        doc_name = str(doc.metadata.get("document", "doc"))
        if doc_name != active_doc:
            active_doc = doc_name
            state = _StructureState(
                part=str(doc.metadata.get("part", "")),
                chapter=str(doc.metadata.get("chapter", "")),
                article=str(doc.metadata.get("article", "")),
                section=str(doc.metadata.get("section", "Mở đầu")),
            )

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.page_content or "") if p.strip()]
        blocks: list[tuple[str, str, int, int]] = []
        cursor = 0
        for para in paragraphs:
            pos = doc.page_content.find(para, cursor)
            start = pos if pos >= 0 else cursor
            end = start + len(para)
            cursor = end
            blocks.append((para, detect_block_type(para), start, end))

        grouped = _group_blocks_into_chunks(blocks, chunk_size, chunk_overlap)
        page = int(doc.metadata.get("page", 1))
        for text, elem_type, c_start, c_end in grouped:
            content_hash = compute_content_hash(text)
            if deduplicate and content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            state.update_from_text(text)
            idx = len(chunks)
            chunk_id = f"{doc_name}_p{page}_c{idx:04d}"
            meta = _build_chunk_metadata(
                doc.metadata,
                chunk_id=chunk_id,
                chunk_index=idx,
                text=text,
                state=state,
                chunk_level="child",
                parent_id="",
                child_ids=[],
                element_type=elem_type,
                char_start=c_start,
                char_end=c_end,
                strategy="recursive_paragraph",
            )
            chunks.append(Document(page_content=text, metadata=meta))
    return chunks


def _chunk_hierarchical_single(
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
    deduplicate: bool,
) -> list[Document]:
    """Produces structure-aware single-level chunks respecting headings, lists, and tables."""
    chunks: list[Document] = []
    seen_hashes: set[str] = set()
    active_doc = ""
    state = _StructureState()

    for doc in documents:
        doc_name = str(doc.metadata.get("document", "doc"))
        if doc_name != active_doc:
            active_doc = doc_name
            state = _StructureState(
                part=str(doc.metadata.get("part", "")),
                chapter=str(doc.metadata.get("chapter", "")),
                article=str(doc.metadata.get("article", "")),
                section=str(doc.metadata.get("section", "Mở đầu")),
            )

        blocks = _split_into_structural_blocks(doc.page_content or "")
        grouped = _group_blocks_into_chunks(blocks, chunk_size, chunk_overlap)
        page = int(doc.metadata.get("page", 1))
        for text, elem_type, c_start, c_end in grouped:
            content_hash = compute_content_hash(text)
            if deduplicate and content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            state.update_from_text(text)
            idx = len(chunks)
            chunk_id = f"{doc_name}_p{page}_c{idx:04d}"
            meta = _build_chunk_metadata(
                doc.metadata,
                chunk_id=chunk_id,
                chunk_index=idx,
                text=text,
                state=state,
                chunk_level="child",
                parent_id="",
                child_ids=[],
                element_type=elem_type,
                char_start=c_start,
                char_end=c_end,
                strategy="hierarchical",
            )
            chunks.append(Document(page_content=text, metadata=meta))
    return chunks


def _chunk_parent_child(
    documents: list[Document],
    *,
    child_size: int,
    child_overlap: int,
    parent_size: int,
    deduplicate: bool,
    strategy_label: str = "parent_child",
) -> tuple[list[Document], list[Document]]:
    """Builds two-level parent-child hierarchy with structure-aware boundaries."""
    child_chunks: list[Document] = []
    parent_chunks: list[Document] = []
    seen_child_hashes: set[str] = set()
    active_doc = ""
    state = _StructureState()

    for doc in documents:
        doc_name = str(doc.metadata.get("document", "doc"))
        if doc_name != active_doc:
            active_doc = doc_name
            state = _StructureState(
                part=str(doc.metadata.get("part", "")),
                chapter=str(doc.metadata.get("chapter", "")),
                article=str(doc.metadata.get("article", "")),
                section=str(doc.metadata.get("section", "Mở đầu")),
            )

        blocks = _split_into_structural_blocks(doc.page_content or "")
        parent_groups = _group_blocks_into_chunks(blocks, parent_size, overlap_chars=0)
        page = int(doc.metadata.get("page", 1))

        for p_text, p_type, p_start, p_end in parent_groups:
            state.update_from_text(p_text)
            p_idx = len(parent_chunks)
            parent_id = f"{doc_name}_p{page}_P{p_idx:04d}"

            p_blocks = _split_into_structural_blocks(p_text)
            child_groups = _group_blocks_into_chunks(p_blocks, child_size, child_overlap)
            local_child_ids: list[str] = []

            for c_text, c_type, rel_start, rel_end in child_groups:
                c_hash = compute_content_hash(c_text)
                if deduplicate and c_hash in seen_child_hashes:
                    continue
                seen_child_hashes.add(c_hash)
                state.update_from_text(c_text)
                c_idx = len(child_chunks)
                child_id = f"{doc_name}_p{page}_c{c_idx:04d}"
                local_child_ids.append(child_id)

                c_meta = _build_chunk_metadata(
                    doc.metadata,
                    chunk_id=child_id,
                    chunk_index=c_idx,
                    text=c_text,
                    state=state,
                    chunk_level="child",
                    parent_id=parent_id,
                    child_ids=[],
                    element_type=c_type,
                    char_start=p_start + rel_start,
                    char_end=p_start + rel_end,
                    strategy=strategy_label,
                )
                child_chunks.append(Document(page_content=c_text, metadata=c_meta))

            if local_child_ids:
                p_meta = _build_chunk_metadata(
                    doc.metadata,
                    chunk_id=parent_id,
                    chunk_index=p_idx,
                    text=p_text,
                    state=state,
                    chunk_level="parent",
                    parent_id="",
                    child_ids=local_child_ids,
                    element_type=p_type,
                    char_start=p_start,
                    char_end=p_end,
                    strategy=strategy_label,
                )
                parent_chunks.append(Document(page_content=p_text, metadata=p_meta))

    return child_chunks, parent_chunks


def chunk_documents(
    documents: list[Document],
    *,
    strategy: ChunkStrategy = "parent_child",
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    child_size: int = DEFAULT_CHILD_SIZE,
    child_overlap: int = DEFAULT_CHILD_OVERLAP,
    parent_size: int = DEFAULT_PARENT_SIZE,
    deduplicate: bool = True,
) -> ChunkingResult:
    """Chunks documents using the requested strategy and returns child/parent documents."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
    if child_size <= 0 or not 0 <= child_overlap < child_size:
        raise ValueError("Require child_size > 0 and 0 <= child_overlap < child_size")
    if parent_size < child_size or parent_size > MAX_PARENT_SIZE:
        raise ValueError(f"Require child_size <= parent_size <= {MAX_PARENT_SIZE}")

    profile = profile_documents(documents)
    resolved_strategy = strategy
    if strategy == "adaptive":
        resolved_strategy, profile = select_adaptive_strategy(documents)

    if resolved_strategy == "baseline":
        children = ragchunking(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            deduplicate=deduplicate,
        )
        return ChunkingResult(
            child_chunks=children,
            parent_chunks=[],
            strategy="baseline",
            profile=profile,
        )

    if resolved_strategy == "recursive_paragraph":
        children = _chunk_recursive_paragraph(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            deduplicate=deduplicate,
        )
        return ChunkingResult(
            child_chunks=children,
            parent_chunks=[],
            strategy="recursive_paragraph",
            profile=profile,
        )

    if resolved_strategy == "hierarchical":
        children = _chunk_hierarchical_single(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            deduplicate=deduplicate,
        )
        return ChunkingResult(
            child_chunks=children,
            parent_chunks=[],
            strategy="hierarchical",
            profile=profile,
        )

    if resolved_strategy == "parent_child":
        children, parents = _chunk_parent_child(
            documents,
            child_size=child_size,
            child_overlap=child_overlap,
            parent_size=parent_size,
            deduplicate=deduplicate,
            strategy_label="adaptive:parent_child" if strategy == "adaptive" else "parent_child",
        )
        return ChunkingResult(
            child_chunks=children,
            parent_chunks=parents,
            strategy=resolved_strategy,
            profile=profile,
        )

    raise ValueError(f"Unsupported chunking strategy: {strategy}")


def evaluate_chunk_intrinsic_metrics(
    chunks: list[Document],
    *,
    min_chars: int = 80,
    max_chars: int = 900,
) -> IntrinsicChunkMetrics:
    """Computes 5 intrinsic chunk quality metrics (BI, SC, ICC, DCC, RC)."""
    if not chunks:
        return IntrinsicChunkMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    bi_scores: list[float] = []
    sc_scores: list[float] = []
    icc_scores: list[float] = []
    dcc_scores: list[float] = []
    rc_scores: list[float] = []

    for idx, doc in enumerate(chunks):
        text = (doc.page_content or "").strip()
        length = len(text)

        # BI: starts cleanly (capital, digit, bullet, or heading) and ends at sentence/line boundary.
        starts_clean = bool(text) and (text[0].isupper() or text[0].isdigit() or text[0] in "-*+•#")
        ends_clean = bool(text) and (text[-1] in ".!?:;)" or "\n" in text[-2:])
        bi_scores.append(
            1.0 if (starts_clean and ends_clean) else (0.5 if starts_clean or ends_clean else 0.0)
        )

        # SC: within configured size envelope.
        sc_scores.append(1.0 if min_chars <= length <= max_chars else 0.0)

        # ICC: lexical overlap between first and second half of chunk (cohesion proxy).
        tokens = re.findall(r"\w+", text.lower())
        if len(tokens) >= 6:
            mid = len(tokens) // 2
            left = set(tokens[:mid])
            right = set(tokens[mid:])
            union = left | right
            icc_scores.append(len(left & right) / len(union) if union else 0.0)
        else:
            icc_scores.append(1.0 if tokens else 0.0)

        # DCC: section_path continuity with adjacent chunk.
        if idx == 0:
            dcc_scores.append(1.0)
        else:
            prev_path = chunks[idx - 1].metadata.get("section_path", "")
            curr_path = doc.metadata.get("section_path", "")
            dcc_scores.append(1.0 if (prev_path and curr_path and prev_path == curr_path) else 0.5)

        # RC: no dangling forward/backward reference at the very end of the chunk.
        rc_scores.append(0.0 if _DANGLING_REF_RE.search(text) else 1.0)

    bi = round(sum(bi_scores) / len(bi_scores), 4)
    sc = round(sum(sc_scores) / len(sc_scores), 4)
    icc = round(sum(icc_scores) / len(icc_scores), 4)
    dcc = round(sum(dcc_scores) / len(dcc_scores), 4)
    rc = round(sum(rc_scores) / len(rc_scores), 4)
    composite = round(0.25 * bi + 0.20 * sc + 0.15 * icc + 0.15 * dcc + 0.25 * rc, 4)

    return IntrinsicChunkMetrics(
        block_integrity=bi,
        size_compliance=sc,
        intrachunk_cohesion=icc,
        document_contextual_coherence=dcc,
        references_completeness=rc,
        composite_score=composite,
    )

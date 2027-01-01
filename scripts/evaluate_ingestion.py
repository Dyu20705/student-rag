"""Offline comparative evaluation for Document Ingestion (Baseline vs P0 v2.0.0).

Usage:
    python scripts/evaluate_ingestion.py [--data-path data/raw/sotaysvk67.pdf] [--output path.json]
"""

import argparse
import json
import re
import time
import tracemalloc
from pathlib import Path
from typing import Any

from student_handbook_rag.config import CHUNK_OVERLAP, CHUNK_SIZE, RAW_DATA_PATH
from student_handbook_rag.loader import (
    INGESTION_VERSION,
    clean_page_text,
    ragchunking,
    ragload,
    resolve_data_path,
)

GOLD_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmark" / "ingestion_gold.json"


def _percentile(sorted_values: list[int], pct: float) -> int:
    """Computes nearest-rank percentile from a sorted non-empty list of ints."""
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, max(0, int(round(pct * (len(sorted_values) - 1)))))
    return sorted_values[idx]


def _legacy_detect_heading(text: str) -> str | None:
    """Reproduces the pre-P0 first-line IGNORECASE heading detector for baseline comparison."""
    patterns = [
        r"^\s*(PHẦN\s+[0-9IVX]+(?:\.[0-9]+)?[:.]?\s*[^\n]+)",
        r"^\s*(Chương\s+[IVXLCDM0-9]+[:.]?\s*[^\n]+)",
        r"^\s*(Điều\s+[0-9]+[:.]?\s*[^\n]+)",
        r"^\s*([I|V|XLCDM]+\.\s+[A-ZÀ-Ỹ\s]{3,}[^\n]*)",
        r"^\s*([0-9]+\.\s+[A-ZÀ-Ỹ\s]{3,}[^\n]*)",
    ]
    for line in text.split("\n"):
        line_clean = line.strip()
        if not line_clean:
            continue
        for pat in patterns:
            if m := re.match(pat, line_clean, re.IGNORECASE):
                return m.group(1).strip()
    return None


def _evaluate_gold(docs: list[Any], gold_path: Path) -> dict[str, Any]:
    """Evaluates extracted documents against manually verified gold page annotations."""
    if not gold_path.exists():
        return {"available": False}
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    by_page = {d.metadata["page"]: d for d in docs}

    page_label_total = 0
    page_label_exact = 0
    article_tp = 0
    article_fp = 0
    article_fn = 0
    clause_false_headings = 0
    legacy_false_headings = 0
    legacy_article_tp = 0
    legacy_article_total = 0

    for item in gold.get("gold_pages", []):
        doc = by_page.get(item["pdf_page_number"])
        if doc is None:
            continue

        if "expected_printed_page_label" in item:
            page_label_total += 1
            if doc.metadata.get("printed_page_label") == item["expected_printed_page_label"]:
                page_label_exact += 1

        legacy_sec = _legacy_detect_heading(clean_page_text(doc.page_content)) or ""
        if "expected_article" in item:
            expected_article = item["expected_article"]
            if doc.metadata.get("article") == expected_article:
                article_tp += 1
            else:
                article_fn += 1
                if doc.metadata.get("article"):
                    article_fp += 1
            legacy_article_total += 1
            if legacy_sec == expected_article:
                legacy_article_tp += 1

        if forbidden := item.get("must_not_be_section"):
            if forbidden in doc.metadata.get("section", ""):
                clause_false_headings += 1
            if forbidden in legacy_sec:
                legacy_false_headings += 1

    precision = article_tp / (article_tp + article_fp) if (article_tp + article_fp) else 0.0
    recall = article_tp / (article_tp + article_fn) if (article_tp + article_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "available": True,
        "gold_pages_checked": len(gold.get("gold_pages", [])),
        "printed_page_label_accuracy": (
            round(page_label_exact / page_label_total, 4) if page_label_total else 0.0
        ),
        "p0_article_precision": round(precision, 4),
        "p0_article_recall": round(recall, 4),
        "p0_article_f1": round(f1, 4),
        "p0_clause_false_headings": clause_false_headings,
        "baseline_legacy_article_exact": (
            round(legacy_article_tp / legacy_article_total, 4) if legacy_article_total else 0.0
        ),
        "baseline_legacy_clause_false_headings": legacy_false_headings,
    }


def evaluate_ingestion(
    data_path: str = RAW_DATA_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Runs ingestion twice and computes extraction, structure, dedup, memory, and gold metrics."""
    resolved = resolve_data_path(data_path)

    tracemalloc.start()
    t0 = time.perf_counter()
    docs = ragload(resolved)
    t1 = time.perf_counter()
    raw_chunks = ragchunking(
        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, deduplicate=False
    )
    t2 = time.perf_counter()
    dedup_chunks = ragchunking(
        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, deduplicate=True
    )
    t3 = time.perf_counter()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    docs_repeat = ragload(resolved)
    chunks_repeat = ragchunking(
        docs_repeat, chunk_size=chunk_size, chunk_overlap=chunk_overlap, deduplicate=True
    )
    deterministic = [c.metadata["chunk_id"] for c in dedup_chunks] == [
        c.metadata["chunk_id"] for c in chunks_repeat
    ] and [c.metadata["content_hash"] for c in dedup_chunks] == [
        c.metadata["content_hash"] for c in chunks_repeat
    ]

    lengths = sorted(c.metadata["char_count"] for c in dedup_chunks)
    total_chars = sum(len(d.page_content) for d in docs)
    total_words = sum(len(d.page_content.split()) for d in docs)

    parts = {c.metadata.get("part", "") for c in dedup_chunks if c.metadata.get("part")}
    chapters = {c.metadata.get("chapter", "") for c in dedup_chunks if c.metadata.get("chapter")}
    articles = {c.metadata.get("article", "") for c in dedup_chunks if c.metadata.get("article")}
    sections = {c.metadata.get("section", "") for c in dedup_chunks if c.metadata.get("section")}

    with_section = sum(
        1 for c in dedup_chunks if c.metadata.get("section") not in ("", "Mở đầu", "Chung")
    )
    with_article = sum(1 for c in dedup_chunks if c.metadata.get("article"))

    raw_count = len(raw_chunks)
    dedup_count = len(dedup_chunks)
    removed = raw_count - dedup_count

    return {
        "ingestion_version": INGESTION_VERSION,
        "source_path": resolved,
        "source_sha256": docs[0].metadata.get("source_sha256", "") if docs else "",
        "extraction_status": docs[0].metadata.get("extraction_status", "") if docs else "",
        "extraction_warnings": docs[0].metadata.get("extraction_warnings", "") if docs else "",
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "latency_ms": {
            "load": round((t1 - t0) * 1000, 2),
            "chunk_raw": round((t2 - t1) * 1000, 2),
            "chunk_dedup": round((t3 - t2) * 1000, 2),
        },
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "extraction": {
            "pages_non_empty": len(docs),
            "total_chars": total_chars,
            "total_words": total_words,
        },
        "structure": {
            "distinct_parts": len(parts),
            "distinct_chapters": len(chapters),
            "distinct_articles": len(articles),
            "distinct_sections": len(sections),
            "section_coverage_ratio": round(with_section / dedup_count, 4) if dedup_count else 0.0,
            "article_coverage_ratio": round(with_article / dedup_count, 4) if dedup_count else 0.0,
        },
        "chunking_and_dedup": {
            "raw_chunks": raw_count,
            "dedup_chunks": dedup_count,
            "duplicates_removed": removed,
            "dedup_ratio": round(removed / raw_count, 4) if raw_count else 0.0,
            "char_len_min": lengths[0] if lengths else 0,
            "char_len_p50": _percentile(lengths, 0.50),
            "char_len_p95": _percentile(lengths, 0.95),
            "char_len_max": lengths[-1] if lengths else 0,
        },
        "gold_evaluation": _evaluate_gold(docs, GOLD_PATH),
        "deterministic": deterministic,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate document ingestion quality and speed.")
    parser.add_argument("--data-path", default=RAW_DATA_PATH, help="Path to PDF or TXT source.")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--output", type=str, default="", help="Optional JSON output path.")
    args = parser.parse_args()

    report = evaluate_ingestion(
        data_path=args.data_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

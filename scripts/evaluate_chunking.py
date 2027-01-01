"""Offline comparative benchmark for RAG chunking strategies (Configs A-E).

Evaluates:
- Config A: baseline (RecursiveCharacterTextSplitter 600/100)
- Config B: recursive_paragraph
- Config C: hierarchical (structure-aware single-level)
- Config D: parent_child (two-level + Auto-Merge retrieval)
- Config E: adaptive (profile-driven strategy + Auto-Merge retrieval)

Usage:
    python scripts/evaluate_chunking.py [--data-path data/raw/sotaysvk67.pdf] [--output path.json]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from student_handbook_rag.chunking import (
    ChunkStrategy,
    chunk_documents,
    evaluate_chunk_intrinsic_metrics,
)
from student_handbook_rag.config import BENCHMARK_PATH, RAW_DATA_PATH
from student_handbook_rag.loader import ragload
from student_handbook_rag.retriever import HierarchicalRetriever


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(pct * (len(ordered) - 1)))))
    return ordered[idx]


def _evaluate_evidence_retrieval(
    benchmark: list[dict[str, Any]],
    retriever: HierarchicalRetriever,
    max_k: int = 5,
) -> dict[str, float]:
    """Evaluates page + keyword evidence retrieval (Recall@1/3/5, MRR, nDCG@5)."""
    answerable = [q for q in benchmark if q.get("answerable", True)]
    if not answerable:
        return {
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "ndcg_at_5": 0.0,
        }

    hit_1 = 0
    hit_3 = 0
    hit_5 = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0

    for item in answerable:
        query = item["question"]
        gold_page = item.get("expected_page")
        gold_book_page = item.get("book_page")
        gold_keywords = [kw.lower() for kw in item.get("gold_keywords", [])]

        results = retriever.retrieve(query, k=max_k)
        rank_hit = 0
        gains: list[float] = []

        for rank, (doc, _) in enumerate(results, start=1):
            text_lower = doc.page_content.lower()
            doc_page = doc.metadata.get("page")
            doc_book_page = doc.metadata.get("book_page")

            page_match = (gold_page and doc_page == gold_page) or (
                gold_book_page and doc_book_page == gold_book_page
            )
            kw_match = any(kw in text_lower for kw in gold_keywords) if gold_keywords else True
            is_relevant = (
                bool(page_match and kw_match) if (gold_page or gold_book_page) else bool(kw_match)
            )

            gains.append(1.0 if is_relevant else 0.0)
            if is_relevant and rank_hit == 0:
                rank_hit = rank

        if rank_hit == 1:
            hit_1 += 1
        if 1 <= rank_hit <= 3:
            hit_3 += 1
        if 1 <= rank_hit <= 5:
            hit_5 += 1
        if rank_hit > 0:
            mrr_sum += 1.0 / rank_hit

        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        ideal_gains = sorted(gains, reverse=True)
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

    n = len(answerable)
    return {
        "total_answerable": n,
        "recall_at_1": round(hit_1 / n, 4),
        "recall_at_3": round(hit_3 / n, 4),
        "recall_at_5": round(hit_5 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "ndcg_at_5": round(ndcg_sum / n, 4),
    }


def run_benchmark(data_path: str, benchmark_path: str) -> dict[str, Any]:
    """Runs comparative evaluation across Configs A-E on the same corpus and QA set."""
    docs = ragload(data_path)
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))

    configs: list[tuple[str, ChunkStrategy]] = [
        ("A_baseline", "baseline"),
        ("B_recursive_paragraph", "recursive_paragraph"),
        ("C_hierarchical", "hierarchical"),
        ("D_parent_child_automerge", "parent_child"),
        ("E_adaptive_automerge", "adaptive"),
    ]

    results: dict[str, Any] = {
        "corpus": data_path,
        "pages_loaded": len(docs),
        "questions_total": len(benchmark),
        "configs": {},
    }

    for label, strategy in configs:
        t0 = time.perf_counter()
        res = chunk_documents(docs, strategy=strategy)
        chunk_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        lengths = [len(c.page_content) for c in res.child_chunks]
        intrinsic = evaluate_chunk_intrinsic_metrics(res.child_chunks)

        retriever = HierarchicalRetriever(
            child_documents=res.child_chunks,
            parent_documents=res.parent_chunks,
            k=5,
        )
        t1 = time.perf_counter()
        retrieval = _evaluate_evidence_retrieval(benchmark, retriever, max_k=5)
        retrieval_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        results["configs"][label] = {
            "resolved_strategy": res.strategy,
            "child_chunks": len(res.child_chunks),
            "parent_chunks": len(res.parent_chunks),
            "mean_child_chars": round(sum(lengths) / max(1, len(lengths)), 1),
            "p95_child_chars": _percentile(lengths, 0.95),
            "chunking_ms": chunk_ms,
            "retrieval_eval_ms": retrieval_ms,
            "intrinsic_metrics": {
                "BI": intrinsic.block_integrity,
                "SC": intrinsic.size_compliance,
                "ICC": intrinsic.intrachunk_cohesion,
                "DCC": intrinsic.document_contextual_coherence,
                "RC": intrinsic.references_completeness,
                "composite": intrinsic.composite_score,
            },
            "evidence_retrieval": retrieval,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RAG chunking configs A-E.")
    parser.add_argument("--data-path", default=RAW_DATA_PATH)
    parser.add_argument("--benchmark-path", default=BENCHMARK_PATH)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    report = run_benchmark(args.data_path, args.benchmark_path)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

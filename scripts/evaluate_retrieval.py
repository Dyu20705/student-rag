"""Offline comparative benchmark for Retrieval & Ranking configurations.

Compares:
- A_baseline_bm25: baseline chunks + BM25 only (no rerank)
- B_hierarchical_bm25: hierarchical chunks + BM25 only (no rerank)
- C_parent_child_rrf: parent_child chunks + RRF (no rerank, no auto-merge)
- D_parent_child_rrf_rerank_automerge: parent_child + RRF + Reranker + Auto-Merge

Usage:
    python scripts/evaluate_retrieval.py [--output docs/benchmark/retrieval_eval_results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from student_handbook_rag.chunking import chunk_documents
from student_handbook_rag.config import BENCHMARK_PATH, RAW_DATA_PATH
from student_handbook_rag.loader import ragload
from student_handbook_rag.ranking import HeuristicCrossTermReranker
from student_handbook_rag.retriever import HierarchicalRetriever


def _percentile_ms(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(pct * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _eval_retriever(
    benchmark: list[dict[str, Any]],
    retriever: HierarchicalRetriever,
    max_k: int = 10,
) -> dict[str, Any]:
    answerable = [q for q in benchmark if q.get("answerable", True)]
    latencies_ms: list[float] = []
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    mrr_sum = 0.0
    ndcg5_sum = 0.0
    ndcg10_sum = 0.0

    for item in answerable:
        query = item["question"]
        gold_page = item.get("expected_page")
        gold_book_page = item.get("book_page")
        gold_keywords = [kw.lower() for kw in item.get("gold_keywords", [])]

        t0 = time.perf_counter()
        results = retriever.retrieve(query, k=max_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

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
            is_rel = (
                bool(page_match and kw_match) if (gold_page or gold_book_page) else bool(kw_match)
            )
            gains.append(1.0 if is_rel else 0.0)
            if is_rel and rank_hit == 0:
                rank_hit = rank

        for k_val in hits:
            if 1 <= rank_hit <= k_val:
                hits[k_val] += 1
        if rank_hit > 0:
            mrr_sum += 1.0 / rank_hit

        for top_n, acc in ((5, "ndcg5"), (10, "ndcg10")):
            sub = gains[:top_n]
            dcg = sum(g / math.log2(i + 2) for i, g in enumerate(sub))
            idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(sub, reverse=True)))
            val = (dcg / idcg) if idcg > 0 else 0.0
            if acc == "ndcg5":
                ndcg5_sum += val
            else:
                ndcg10_sum += val

    n = max(1, len(answerable))
    return {
        "total_answerable": len(answerable),
        "recall_at_1": round(hits[1] / n, 4),
        "recall_at_3": round(hits[3] / n, 4),
        "recall_at_5": round(hits[5] / n, 4),
        "recall_at_10": round(hits[10] / n, 4),
        "mrr_at_10": round(mrr_sum / n, 4),
        "ndcg_at_5": round(ndcg5_sum / n, 4),
        "ndcg_at_10": round(ndcg10_sum / n, 4),
        "p50_latency_ms": _percentile_ms(latencies_ms, 0.50),
        "p95_latency_ms": _percentile_ms(latencies_ms, 0.95),
    }


def run_benchmark(data_path: str, benchmark_path: str) -> dict[str, Any]:
    """Runs comparative retrieval/ranking evaluation across Configs A-D."""
    docs = ragload(data_path)
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))

    base_res = chunk_documents(docs, strategy="baseline")
    hier_res = chunk_documents(docs, strategy="hierarchical")
    pc_res = chunk_documents(docs, strategy="parent_child")

    configs = {
        "A_baseline_bm25": HierarchicalRetriever(
            child_documents=base_res.child_chunks,
            k=10,
            fusion_mode="slot_legacy",
            reranker=None,
        ),
        "B_hierarchical_bm25": HierarchicalRetriever(
            child_documents=hier_res.child_chunks,
            k=10,
            fusion_mode="slot_legacy",
            reranker=None,
        ),
        "C_parent_child_rrf": HierarchicalRetriever(
            child_documents=pc_res.child_chunks,
            k=10,
            fusion_mode="rrf",
            reranker=None,
        ),
        "D_parent_child_rrf_rerank_automerge": HierarchicalRetriever(
            child_documents=pc_res.child_chunks,
            parent_documents=pc_res.parent_chunks,
            k=10,
            fusion_mode="rrf",
            reranker=HeuristicCrossTermReranker(),
            rerank_candidates=40,
        ),
    }

    return {
        "corpus": data_path,
        "questions_total": len(benchmark),
        "configs": {
            name: _eval_retriever(benchmark, ret, max_k=10) for name, ret in configs.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Retrieval & Ranking configs A-D.")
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

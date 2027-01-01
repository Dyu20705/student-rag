"""Deterministic retrieval metrics computed strictly from golden labels."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from student_handbook_rag.evaluation.datasets import GoldenExample


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Computes Recall@K as the fraction of relevant IDs retrieved in the top K."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Computes Precision@K as the fraction of top-K retrieved IDs that are relevant."""
    if k <= 0:
        return 0.0
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return hits / len(top_k)


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Computes Reciprocal Rank@K for the first relevant item in top K."""
    if not relevant_ids or k <= 0:
        return 0.0
    for rank, item_id in enumerate(retrieved_ids[:k], start=1):
        if item_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Computes binary nDCG@K normalized against the ideal ranking of relevant items."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = list(retrieved_ids[:k])
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item_id in enumerate(top_k, start=1)
        if item_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def context_precision(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Computes mean precision at each relevant rank (ranking-aware context focus)."""
    if not relevant_ids or not retrieved_ids:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_ids)


def evaluate_retrieval_batch(
    examples: Sequence[GoldenExample],
    retrieve_ids_fn: Callable[[str, int], Sequence[str]],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Evaluates retrieval metrics across answerable golden examples."""
    answerable = [
        ex
        for ex in examples
        if ex.answerable and (ex.relevant_chunk_ids or ex.relevant_document_ids)
    ]
    total = len(answerable)
    if total == 0:
        return {
            "total_evaluated": 0,
            "k": k,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "details": [],
        }

    recall_sum = 0.0
    precision_sum = 0.0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    ctx_prec_sum = 0.0
    details: list[dict[str, Any]] = []

    for ex in answerable:
        relevant = set(ex.relevant_chunk_ids or ex.relevant_document_ids)
        retrieved = list(retrieve_ids_fn(ex.question, k))
        r_k = recall_at_k(retrieved, relevant, k)
        p_k = precision_at_k(retrieved, relevant, k)
        mrr = mrr_at_k(retrieved, relevant, k)
        ndcg = ndcg_at_k(retrieved, relevant, k)
        c_prec = context_precision(retrieved, relevant)

        recall_sum += r_k
        precision_sum += p_k
        mrr_sum += mrr
        ndcg_sum += ndcg
        ctx_prec_sum += c_prec

        details.append(
            {
                "id": ex.id,
                "recall_at_k": r_k,
                "precision_at_k": p_k,
                "mrr_at_k": mrr,
                "ndcg_at_k": ndcg,
                "context_precision": c_prec,
                "retrieved_ids": retrieved[:k],
            }
        )

    return {
        "total_evaluated": total,
        "k": k,
        "recall_at_k": recall_sum / total,
        "precision_at_k": precision_sum / total,
        "mrr_at_k": mrr_sum / total,
        "ndcg_at_k": ndcg_sum / total,
        "context_precision": ctx_prec_sum / total,
        "context_recall": recall_sum / total,
        "details": details,
    }

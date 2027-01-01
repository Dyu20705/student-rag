"""Retrieval, generation, citation, and system evaluation metrics (P0.1)."""

from student_handbook_rag.evaluation.metrics.citation import evaluate_citations_batch
from student_handbook_rag.evaluation.metrics.generation import evaluate_generation_batch
from student_handbook_rag.evaluation.metrics.retrieval import (
    evaluate_retrieval_batch,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from student_handbook_rag.evaluation.metrics.system import evaluate_system_batch, percentile

__all__ = [
    "evaluate_citations_batch",
    "evaluate_generation_batch",
    "evaluate_retrieval_batch",
    "evaluate_system_batch",
    "mrr_at_k",
    "ndcg_at_k",
    "percentile",
    "precision_at_k",
    "recall_at_k",
]

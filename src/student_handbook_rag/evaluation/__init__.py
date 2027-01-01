"""Evaluation package for measurable, reproducible RAG quality checks (P0.1)."""

from student_handbook_rag.evaluation.datasets import GoldenExample, load_golden_jsonl

__all__ = ["GoldenExample", "load_golden_jsonl"]

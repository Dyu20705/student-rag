"""System-level RAG evaluation metrics: latency percentiles, tokens, cost, and abstention."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SystemTraceRecord:
    """Captures per-request latency, token usage, cost, and abstention outcome."""

    example_id: str
    end_to_end_ms: float
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    failed: bool = False
    expected_answerable: bool = True
    actual_abstained: bool = False


def percentile(values: Sequence[float], pct: float) -> float:
    """Computes linear-interpolated percentile (0-100) for a sequence of floats."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_vals[low])
    fraction = rank - low
    return float(sorted_vals[low] + fraction * (sorted_vals[high] - sorted_vals[low]))


def evaluate_system_batch(records: Sequence[SystemTraceRecord]) -> dict[str, float | int]:
    """Aggregates latency percentiles, token usage, cost, failure rate, and abstention accuracy."""
    total = len(records)
    if total == 0:
        return {
            "total_requests": 0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "retrieval_p95_ms": 0.0,
            "generation_p95_ms": 0.0,
            "avg_input_tokens": 0.0,
            "avg_output_tokens": 0.0,
            "total_cost_usd": 0.0,
            "cost_per_query_usd": 0.0,
            "failure_rate": 0.0,
            "abstention_accuracy": 0.0,
        }

    e2e = [r.end_to_end_ms for r in records]
    ret = [r.retrieval_ms for r in records]
    gen = [r.generation_ms for r in records]
    failures = sum(1 for r in records if r.failed)
    abstention_correct = sum(
        1
        for r in records
        if (not r.expected_answerable and r.actual_abstained)
        or (r.expected_answerable and not r.actual_abstained)
    )
    total_cost = sum(r.estimated_cost_usd for r in records)

    return {
        "total_requests": total,
        "p50_ms": percentile(e2e, 50),
        "p95_ms": percentile(e2e, 95),
        "p99_ms": percentile(e2e, 99),
        "retrieval_p95_ms": percentile(ret, 95),
        "generation_p95_ms": percentile(gen, 95),
        "avg_input_tokens": sum(r.input_tokens for r in records) / total,
        "avg_output_tokens": sum(r.output_tokens for r in records) / total,
        "total_cost_usd": total_cost,
        "cost_per_query_usd": total_cost / total,
        "failure_rate": failures / total,
        "abstention_accuracy": abstention_correct / total,
    }

"""Reproducible evaluation runner with regression threshold gating (P0.1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from student_handbook_rag.evaluation.datasets import GoldenExample
from student_handbook_rag.evaluation.metrics.citation import evaluate_citations_batch
from student_handbook_rag.evaluation.metrics.generation import (
    GenerationPrediction,
    evaluate_generation_batch,
)
from student_handbook_rag.evaluation.metrics.retrieval import evaluate_retrieval_batch
from student_handbook_rag.evaluation.metrics.system import (
    SystemTraceRecord,
    evaluate_system_batch,
)


@dataclass(frozen=True)
class EvaluationThresholds:
    """Defines minimum acceptable metric thresholds for CI regression gating."""

    min_recall_at_k: float = 0.0
    min_ndcg_at_k: float = 0.0
    min_faithfulness: float = 0.0
    min_citation_precision: float = 0.0
    min_abstention_accuracy: float = 0.0
    max_failure_rate: float = 1.0


def check_thresholds(
    report: dict[str, Any],
    thresholds: EvaluationThresholds,
) -> tuple[bool, list[str]]:
    """Checks evaluation report metrics against regression thresholds."""
    failures: list[str] = []
    ret = report["retrieval"]
    gen = report["generation"]
    cit = report["citation"]
    sys_m = report["system"]

    if ret["recall_at_k"] < thresholds.min_recall_at_k:
        failures.append(f"recall_at_k {ret['recall_at_k']:.3f} < {thresholds.min_recall_at_k:.3f}")
    if ret["ndcg_at_k"] < thresholds.min_ndcg_at_k:
        failures.append(f"ndcg_at_k {ret['ndcg_at_k']:.3f} < {thresholds.min_ndcg_at_k:.3f}")
    if gen["faithfulness"] < thresholds.min_faithfulness:
        failures.append(
            f"faithfulness {gen['faithfulness']:.3f} < {thresholds.min_faithfulness:.3f}"
        )
    if cit["citation_precision"] < thresholds.min_citation_precision:
        failures.append(
            f"citation_precision {cit['citation_precision']:.3f} < {thresholds.min_citation_precision:.3f}"
        )
    if sys_m["abstention_accuracy"] < thresholds.min_abstention_accuracy:
        failures.append(
            f"abstention_accuracy {sys_m['abstention_accuracy']:.3f} < {thresholds.min_abstention_accuracy:.3f}"
        )
    if sys_m["failure_rate"] > thresholds.max_failure_rate:
        failures.append(
            f"failure_rate {sys_m['failure_rate']:.3f} > {thresholds.max_failure_rate:.3f}"
        )

    return (len(failures) == 0, failures)


def run_deterministic_evaluation(
    examples: Sequence[GoldenExample],
    *,
    retrieve_ids_fn: Callable[[str, int], Sequence[str]],
    predictions: dict[str, GenerationPrediction],
    system_records: Sequence[SystemTraceRecord],
    k: int = 5,
    approved_chunk_ids: set[str] | None = None,
    thresholds: EvaluationThresholds | None = None,
    versions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Runs all four evaluation metric suites and evaluates optional CI thresholds."""
    retrieval = evaluate_retrieval_batch(examples, retrieve_ids_fn, k=k)
    generation = evaluate_generation_batch(examples, predictions)
    citation = evaluate_citations_batch(
        examples, predictions, approved_chunk_ids=approved_chunk_ids
    )
    system = evaluate_system_batch(system_records)

    report: dict[str, Any] = {
        "versions": versions
        or {
            "dataset_version": examples[0].dataset_version if examples else "unknown",
            "evaluator_version": "deterministic-1.0.0",
        },
        "retrieval": retrieval,
        "generation": generation,
        "citation": citation,
        "system": system,
    }
    if thresholds is not None:
        passed, gate_failures = check_thresholds(report, thresholds)
        report["gate_passed"] = passed
        report["gate_failures"] = gate_failures
    else:
        report["gate_passed"] = True
        report["gate_failures"] = []
    return report

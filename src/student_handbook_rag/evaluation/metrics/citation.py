"""Citation quality metrics: precision, recall, coverage, and source validity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from student_handbook_rag.evaluation.datasets import GoldenExample
from student_handbook_rag.evaluation.metrics.generation import GenerationPrediction
from student_handbook_rag.verifier import ClaimVerifier


def evaluate_citations_batch(
    examples: Sequence[GoldenExample],
    predictions: dict[str, GenerationPrediction],
    *,
    approved_chunk_ids: set[str] | None = None,
    verifier: ClaimVerifier | None = None,
) -> dict[str, Any]:
    """Evaluates citation precision, recall, coverage, and source validity."""
    claim_verifier = verifier or ClaimVerifier()
    answerable = [ex for ex in examples if ex.answerable]
    total = len(answerable)
    if total == 0:
        return {
            "total_evaluated": 0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_coverage": 0.0,
            "source_validity": 0.0,
            "details": [],
        }

    prec_sum = 0.0
    rec_sum = 0.0
    cov_sum = 0.0
    valid_sum = 0.0
    details: list[dict[str, Any]] = []

    for ex in answerable:
        pred = predictions.get(ex.id)
        if pred is None or pred.is_refusal or pred.error:
            details.append({"id": ex.id, "status": "missing_or_refused"})
            continue

        cited = list(pred.cited_chunk_ids)
        context_ids = {
            str(doc.metadata.get("chunk_id") or "")
            for doc in pred.context_docs
            if doc.metadata.get("chunk_id")
        }
        valid_pool = approved_chunk_ids if approved_chunk_ids is not None else context_ids
        source_validity = (
            sum(1 for cid in cited if cid in valid_pool) / len(cited) if cited else 0.0
        )

        ver_res = claim_verifier.verify_answer(pred.answer, list(pred.context_docs))
        total_claims = len(ver_res.claims)
        supported_claims = [c for c in ver_res.claims if c.label == "supported"]
        evidence_chunk_ids = {ev.chunk_id for c in supported_claims for ev in c.evidence}

        citation_precision = (
            sum(1 for cid in cited if cid in evidence_chunk_ids) / len(cited) if cited else 0.0
        )
        expected = set(ex.expected_citations)
        if expected:
            citation_recall = len(set(cited) & expected) / len(expected)
        else:
            citation_recall = len(supported_claims) / total_claims if total_claims else 0.0

        cited_set = set(cited)
        claims_with_cited_evidence = sum(
            1 for c in supported_claims if any(ev.chunk_id in cited_set for ev in c.evidence)
        )
        citation_coverage = claims_with_cited_evidence / total_claims if total_claims > 0 else 0.0

        prec_sum += citation_precision
        rec_sum += citation_recall
        cov_sum += citation_coverage
        valid_sum += source_validity

        details.append(
            {
                "id": ex.id,
                "citation_precision": citation_precision,
                "citation_recall": citation_recall,
                "citation_coverage": citation_coverage,
                "source_validity": source_validity,
            }
        )

    return {
        "total_evaluated": total,
        "citation_precision": prec_sum / total,
        "citation_recall": rec_sum / total,
        "citation_coverage": cov_sum / total,
        "source_validity": valid_sum / total,
        "details": details,
    }

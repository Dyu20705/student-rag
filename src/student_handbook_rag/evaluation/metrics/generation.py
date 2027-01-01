"""Deterministic generation metrics using ClaimVerifier and reference overlap."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from student_handbook_rag.evaluation.datasets import GoldenExample
from student_handbook_rag.verifier import ClaimVerifier

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


@dataclass(frozen=True)
class GenerationPrediction:
    """Represents a model prediction and its retrieved context for evaluation."""

    example_id: str
    answer: str
    context_docs: Sequence[Document] = ()
    cited_chunk_ids: Sequence[str] = ()
    is_refusal: bool = False
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 1.0 if not pred_tokens and not ref_tokens else 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_generation_batch(
    examples: Sequence[GoldenExample],
    predictions: dict[str, GenerationPrediction],
    *,
    verifier: ClaimVerifier | None = None,
) -> dict[str, Any]:
    """Evaluates answer correctness, faithfulness, completeness, hallucination, and utilization."""
    claim_verifier = verifier or ClaimVerifier()
    answerable = [ex for ex in examples if ex.answerable]
    total = len(answerable)
    if total == 0:
        return {
            "total_evaluated": 0,
            "answer_correctness": 0.0,
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "completeness": 0.0,
            "hallucination_rate": 0.0,
            "context_utilization": 0.0,
            "details": [],
        }

    correctness_sum = 0.0
    faithfulness_sum = 0.0
    relevance_sum = 0.0
    completeness_sum = 0.0
    hallucination_sum = 0.0
    utilization_sum = 0.0
    details: list[dict[str, Any]] = []

    for ex in answerable:
        pred = predictions.get(ex.id)
        if pred is None or pred.error or pred.is_refusal:
            details.append({"id": ex.id, "status": "missing_or_refused"})
            continue

        correctness = _token_f1(pred.answer, ex.reference_answer) if ex.reference_answer else 0.0
        relevance = _token_f1(pred.answer, ex.question)
        ver_res = claim_verifier.verify_answer(pred.answer, list(pred.context_docs))
        total_claims = len(ver_res.claims)
        faithfulness = ver_res.supported_ratio if total_claims > 0 else 0.0
        non_supported = sum(1 for c in ver_res.claims if c.label != "supported")
        hallucination = non_supported / total_claims if total_claims > 0 else 0.0

        if ex.reference_claims:
            covered = sum(
                1 for claim in ex.reference_claims if _token_f1(pred.answer, claim) >= 0.4
            )
            completeness = covered / len(ex.reference_claims)
        else:
            completeness = correctness

        used_chunks = {
            ev.chunk_id
            for claim in ver_res.claims
            for ev in claim.evidence
            if claim.label == "supported"
        }
        utilization = len(used_chunks) / len(pred.context_docs) if pred.context_docs else 0.0

        correctness_sum += correctness
        faithfulness_sum += faithfulness
        relevance_sum += relevance
        completeness_sum += completeness
        hallucination_sum += hallucination
        utilization_sum += utilization

        details.append(
            {
                "id": ex.id,
                "answer_correctness": correctness,
                "faithfulness": faithfulness,
                "answer_relevance": relevance,
                "completeness": completeness,
                "hallucination_rate": hallucination,
                "context_utilization": utilization,
            }
        )

    return {
        "total_evaluated": total,
        "answer_correctness": correctness_sum / total,
        "faithfulness": faithfulness_sum / total,
        "answer_relevance": relevance_sum / total,
        "completeness": completeness_sum / total,
        "hallucination_rate": hallucination_sum / total,
        "context_utilization": utilization_sum / total,
        "details": details,
    }

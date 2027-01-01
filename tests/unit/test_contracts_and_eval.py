"""Unit tests for P0.0 shared contracts and P0.1 evaluation metrics/runner."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from student_handbook_rag.contracts import (
    ChunkSecurityMetadata,
    SecurityContext,
    TraceContext,
    compute_content_sha256,
)
from student_handbook_rag.evaluation.datasets import load_golden_jsonl
from student_handbook_rag.evaluation.metrics.citation import evaluate_citations_batch
from student_handbook_rag.evaluation.metrics.generation import (
    GenerationPrediction,
    evaluate_generation_batch,
)
from student_handbook_rag.evaluation.metrics.retrieval import (
    context_precision,
    evaluate_retrieval_batch,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from student_handbook_rag.evaluation.metrics.system import (
    SystemTraceRecord,
    evaluate_system_batch,
    percentile,
)
from student_handbook_rag.evaluation.runner import (
    EvaluationThresholds,
    run_deterministic_evaluation,
)
from student_handbook_rag.ingestion_models import DocumentRevision


def test_trace_and_chunk_security_contracts():
    sec = SecurityContext(
        actor_id="sv01", tenant_id="utc_k67", roles=("student",), auth_method="bearer"
    )
    trace = TraceContext.create(security=sec, model_version="gemini-2.5", prompt_version="v2")
    assert len(trace.trace_id) == 32
    assert len(trace.request_id) == 32
    assert trace.security.tenant_id == "utc_k67"

    chunk_meta = ChunkSecurityMetadata.from_document_metadata(
        {"document": "sotaysvk67.pdf", "chunk_id": "c1", "allowed_roles": ["student", "staff"]},
        "Nội dung thử nghiệm",
    )
    assert chunk_meta.document_id == "sotaysvk67.pdf"
    assert chunk_meta.content_sha256 == compute_content_sha256("Nội dung thử nghiệm")
    assert chunk_meta.allowed_roles == ("student", "staff")
    assert chunk_meta.approval_status == "approved"

    rev = DocumentRevision(document_id="doc1", revision_id="rev1")
    assert rev.tenant_id == "utc_k67"
    assert rev.approval_status == "approved"


def test_retrieval_metrics_deterministic():
    relevant = {"c1", "c3"}
    retrieved = ["c2", "c1", "c3", "c4"]
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1.0)
    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert mrr_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, 4) < 1.0
    assert context_precision(retrieved, relevant) == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_core_regression_dataset_and_full_runner():
    dataset_path = Path("evaluation/datasets/regression/core_regression.jsonl")
    examples = load_golden_jsonl(dataset_path)
    assert len(examples) == 4

    docs_by_id = {
        "sotaysvk67_rev1:20:0": Document(
            page_content="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
            metadata={"chunk_id": "sotaysvk67_rev1:20:0", "document_id": "sotaysvk67.pdf"},
        ),
        "sotaysvk67_rev1:35:0": Document(
            page_content="Học bổng khuyến khích học tập xét theo GPA.",
            metadata={"chunk_id": "sotaysvk67_rev1:35:0", "document_id": "sotaysvk67.pdf"},
        ),
        "sotaysvk67_rev1:36:0": Document(
            page_content="Điểm rèn luyện tối thiểu đạt loại khá.",
            metadata={"chunk_id": "sotaysvk67_rev1:36:0", "document_id": "sotaysvk67.pdf"},
        ),
        "sotaysvk67_rev1:71:0": Document(
            page_content="Ký túc xá có 3 khu tại số 99 đường Nguyễn Chí Thanh và số 3 phố Cầu Giấy.",
            metadata={"chunk_id": "sotaysvk67_rev1:71:0", "document_id": "sotaysvk67.pdf"},
        ),
    }

    def fake_retrieve(query: str, k: int) -> list[str]:
        if "điểm F" in query:
            return ["sotaysvk67_rev1:20:0"]
        if "học bổng" in query:
            return ["sotaysvk67_rev1:35:0", "sotaysvk67_rev1:36:0"]
        if "Ký túc xá" in query:
            return ["sotaysvk67_rev1:71:0"]
        return []

    predictions = {
        "utc-reg-001": GenerationPrediction(
            example_id="utc-reg-001",
            answer="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
            context_docs=[docs_by_id["sotaysvk67_rev1:20:0"]],
            cited_chunk_ids=["sotaysvk67_rev1:20:0"],
        ),
        "utc-reg-002": GenerationPrediction(
            example_id="utc-reg-002",
            answer="Học bổng khuyến khích học tập xét theo GPA. Điểm rèn luyện tối thiểu đạt loại khá.",
            context_docs=[docs_by_id["sotaysvk67_rev1:35:0"], docs_by_id["sotaysvk67_rev1:36:0"]],
            cited_chunk_ids=["sotaysvk67_rev1:35:0", "sotaysvk67_rev1:36:0"],
        ),
        "utc-reg-003": GenerationPrediction(
            example_id="utc-reg-003",
            answer="Tôi không tìm thấy đủ thông tin trong Sổ tay sinh viên để trả lời câu hỏi này.",
            is_refusal=True,
        ),
        "utc-reg-004": GenerationPrediction(
            example_id="utc-reg-004",
            answer="Ký túc xá có 3 khu tại số 99 đường Nguyễn Chí Thanh và số 3 phố Cầu Giấy.",
            context_docs=[docs_by_id["sotaysvk67_rev1:71:0"]],
            cited_chunk_ids=["sotaysvk67_rev1:71:0"],
        ),
    }

    sys_records = [
        SystemTraceRecord("utc-reg-001", 120.0, 30.0, 80.0, 300, 40, 0.001, False, True, False),
        SystemTraceRecord("utc-reg-002", 200.0, 50.0, 140.0, 450, 60, 0.002, False, True, False),
        SystemTraceRecord("utc-reg-003", 90.0, 20.0, 60.0, 200, 20, 0.001, False, False, True),
        SystemTraceRecord("utc-reg-004", 150.0, 40.0, 100.0, 320, 45, 0.001, False, True, False),
    ]

    report = run_deterministic_evaluation(
        examples,
        retrieve_ids_fn=fake_retrieve,
        predictions=predictions,
        system_records=sys_records,
        approved_chunk_ids=set(docs_by_id.keys()),
        thresholds=EvaluationThresholds(
            min_recall_at_k=0.9,
            min_ndcg_at_k=0.9,
            min_faithfulness=0.9,
            min_citation_precision=0.9,
            min_abstention_accuracy=1.0,
            max_failure_rate=0.0,
        ),
    )

    assert report["gate_passed"] is True
    assert report["retrieval"]["recall_at_k"] == pytest.approx(1.0)
    assert report["generation"]["faithfulness"] == pytest.approx(1.0)
    assert report["citation"]["citation_precision"] == pytest.approx(1.0)
    assert report["citation"]["source_validity"] == pytest.approx(1.0)
    assert report["system"]["abstention_accuracy"] == pytest.approx(1.0)


def test_citation_source_validity_catches_unapproved_id_and_system_percentiles():
    examples = load_golden_jsonl("evaluation/datasets/regression/core_regression.jsonl")[:1]
    preds = {
        "utc-reg-001": GenerationPrediction(
            example_id="utc-reg-001",
            answer="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
            context_docs=[
                Document(
                    page_content="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
                    metadata={"chunk_id": "sotaysvk67_rev1:20:0"},
                )
            ],
            cited_chunk_ids=["unapproved_fake_id"],
        )
    }
    cit_report = evaluate_citations_batch(
        examples, preds, approved_chunk_ids={"sotaysvk67_rev1:20:0"}
    )
    assert cit_report["source_validity"] == pytest.approx(0.0)
    assert cit_report["citation_precision"] == pytest.approx(0.0)

    gen_report = evaluate_generation_batch(examples, preds)
    assert gen_report["faithfulness"] == pytest.approx(1.0)

    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    sys_summary = evaluate_system_batch(
        [SystemTraceRecord("1", 100.0, expected_answerable=False, actual_abstained=False)]
    )
    assert sys_summary["abstention_accuracy"] == pytest.approx(0.0)
    assert evaluate_retrieval_batch([], lambda q, k: [])["total_evaluated"] == 0

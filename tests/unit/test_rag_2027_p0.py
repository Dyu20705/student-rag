"""Unit tests for the 2027 P0 RAG pipeline: QueryPlanner, ContextBuilder, and ClaimVerifier."""

from __future__ import annotations

from unittest.mock import MagicMock

from langchain_core.documents import Document

from student_handbook_rag.chain import REFUSAL_ANSWER, StudentHandbookRAG
from student_handbook_rag.context_builder import EvidenceContextBuilder
from student_handbook_rag.query_planner import (
    AdaptiveQueryPlanner,
    extract_evidence_anchors,
    validate_anchor_preservation,
)
from student_handbook_rag.verifier import ClaimVerifier, extract_atomic_claims


def test_query_planner_keeps_simple_factual_without_rewrite():
    planner = AdaptiveQueryPlanner()
    plan = planner.plan("Trang thông tin điện tử của trường là gì?")
    assert plan.query_class == "simple_factual"
    assert plan.retrieval_branches == ("Trang thông tin điện tử của trường là gì?",)
    assert plan.subqueries == ()


def test_query_planner_preserves_anchors_and_expands_acronyms():
    anchors = extract_evidence_anchors("Điều 9 quy định điểm F nhỏ hơn 1,0 ở QLĐT như thế nào?")
    assert "Điều 9" in anchors.structural_refs
    assert "1,0" in anchors.numbers
    assert "QLĐT" in anchors.acronyms

    assert validate_anchor_preservation(
        anchors, "Điều 9 quy định điểm F nhỏ hơn 1,0 ở QLĐT (Quản lý đào tạo)"
    )
    assert not validate_anchor_preservation(anchors, "Quy định điểm trượt ở cổng đào tạo")

    planner = AdaptiveQueryPlanner()
    plan = planner.plan("Cách đăng ký BHYT tại QLĐT?")
    assert plan.query_class == "technical_terminology"
    assert len(plan.retrieval_branches) == 2
    assert plan.retrieval_branches[0] == "Cách đăng ký BHYT tại QLĐT?"
    assert "Bảo hiểm y tế" in plan.retrieval_branches[1]


def test_query_planner_decomposes_multi_hop_and_fuses():
    planner = AdaptiveQueryPlanner(max_subqueries=3)
    mock_retriever = MagicMock()
    doc_a = Document(
        page_content="Học bổng khuyến khích học tập xét theo GPA.", metadata={"chunk_id": "c1"}
    )
    doc_b = Document(
        page_content="Điểm rèn luyện tối thiểu đạt loại khá.", metadata={"chunk_id": "c2"}
    )
    mock_retriever.retrieve.side_effect = [
        [(doc_a, 1.0)],
        [(doc_a, 1.0)],
        [(doc_b, 1.0)],
    ]

    plan, fused = planner.execute_retrieval(
        mock_retriever,
        "Điều kiện xét học bổng là gì và điểm rèn luyện yêu cầu bao nhiêu?",
        k=5,
    )
    assert plan.query_class == "multi_hop"
    assert len(plan.subqueries) == 2
    assert {doc.metadata["chunk_id"] for doc, _ in fused} == {"c1", "c2"}


def test_context_builder_deduplicates_and_enforces_token_budget():
    planner = AdaptiveQueryPlanner()
    plan = planner.plan("Điều kiện nhận điểm F và ngưỡng 1,0")
    builder = EvidenceContextBuilder(
        context_window_tokens=1600,
        system_reserve_tokens=400,
        output_reserve_tokens=400,
        safety_margin_tokens=200,
    )
    d1 = Document(
        page_content="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
        metadata={"chunk_id": "c1", "document": "sotaysvk67.pdf", "page": 20, "book_page": 18},
    )
    d1_near_dup = Document(
        page_content="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
        metadata={"chunk_id": "c2", "document": "sotaysvk67.pdf", "page": 20, "book_page": 18},
    )
    d2_cond = Document(
        page_content="Trừ trường hợp có lý do chính đáng được trưởng khoa xác nhận, sinh viên không được vắng thi.",
        metadata={"chunk_id": "c3", "document": "sotaysvk67.pdf", "page": 21, "book_page": 19},
    )

    built = builder.build([(d1, 0.9), (d1_near_dup, 0.85), (d2_cond, 0.8)], plan)
    assert built.duplicates_removed == 1
    assert built.tokens_used <= built.token_budget
    assert [d.metadata["chunk_id"] for d, _ in built.selected_docs] == ["c1", "c3"]


def test_claim_verifier_supports_valid_claims_and_catches_contradictions():
    evidence = [
        Document(
            page_content="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
            metadata={"chunk_id": "c1", "document": "sotaysvk67.pdf"},
        )
    ]
    verifier = ClaimVerifier(support_threshold=0.45)

    ok_res = verifier.verify_answer(
        "Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
        evidence,
    )
    assert ok_res.decision == "accept"
    assert not ok_res.should_abstain
    assert ok_res.claims[0].label == "supported"
    assert ok_res.claims[0].evidence[0].chunk_id == "c1"
    assert ok_res.claims[0].evidence[0].span_end > ok_res.claims[0].evidence[0].span_start

    # Misleading / contradicted numeric threshold (2,0 instead of 1,0)
    bad_res = verifier.verify_answer(
        "Sinh viên có điểm thi kết thúc học phần nhỏ hơn 2,0 bị đánh giá không đạt và nhận điểm F.",
        evidence,
    )
    assert bad_res.should_abstain
    assert bad_res.claims[0].label == "contradicted"


def test_extract_atomic_claims_preserves_decimals_and_urls():
    text = "Website chính thức là http://www.utc.edu.vn/. Điểm đạt tối thiểu là 1,0 hoặc 4.0 theo thang 4."
    claims = extract_atomic_claims(text)
    assert len(claims) == 2
    assert "http://www.utc.edu.vn/" in claims[0]
    assert "4.0" in claims[1]


def test_chain_abstains_when_verifier_detects_unsupported_or_contradicted_claim():
    doc = Document(
        page_content="Ký túc xá có 3 khu tại số 99 đường Nguyễn Chí Thanh và số 3 phố Cầu Giấy.",
        metadata={"chunk_id": "c1", "document": "sotaysvk67.pdf", "page": 71, "book_page": 69},
    )
    mock_retriever = MagicMock()
    mock_retriever.k = 3
    mock_retriever.retrieve.return_value = [(doc, 1.0)]

    rag = StudentHandbookRAG(retriever=mock_retriever, llm=MagicMock())
    rag.chain = MagicMock()
    # LLM hallucinates 5 khu instead of 3 khu
    rag.chain.invoke.return_value = (
        '{"answer":"Ký túc xá có 5 khu tại số 99 đường Nguyễn Chí Thanh.",'
        '"citation_ids":["c1"],"insufficient_context":false}'
    )

    res = rag.query("Ký túc xá có mấy khu?")
    assert res["status"] == "refused"
    assert res["is_insufficient_context"] is True
    assert res["answer"] == REFUSAL_ANSWER
    assert res["sources"] == []
    assert res["verification"]["contradicted_count"] == 1

"""Unit tests for P0.3 hierarchical tracing, metrics aggregation, and PII/secret redaction."""

from __future__ import annotations

from unittest.mock import MagicMock

from langchain_core.documents import Document

from student_handbook_rag.chain import StudentHandbookRAG
from student_handbook_rag.contracts import SecurityContext
from student_handbook_rag.observability import ObservabilityMetrics, redact_payload, redact_text


def test_redaction_strips_secrets_and_pii():
    raw = "Authorization: Bearer abc.def.ghi key=AIzaSyDummySecretKey1234567890 email=sv@utc.edu.vn phone=0912345678"
    cleaned = redact_text(raw)
    assert "abc.def.ghi" not in cleaned
    assert "AIzaSyDummySecretKey1234567890" not in cleaned
    assert "sv@utc.edu.vn" not in cleaned
    assert "0912345678" not in cleaned

    nested = redact_payload(
        {"authorization": "Bearer xyz", "nested": [{"api_key": "sk-1234567890abcdef"}]}
    )
    assert nested["authorization"] == "[REDACTED]"
    assert nested["nested"][0]["api_key"] == "[REDACTED]"


def test_rag_query_emits_hierarchical_spans_and_metrics():
    doc = Document(
        page_content="Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
        metadata={"chunk_id": "c1", "document": "sotaysvk67.pdf", "page": 20, "book_page": 18},
    )
    mock_retriever = MagicMock()
    mock_retriever.k = 3
    mock_retriever.retrieve.return_value = [(doc, 0.95)]

    metrics = ObservabilityMetrics()
    rag = StudentHandbookRAG(retriever=mock_retriever, llm=MagicMock(), metrics=metrics)
    rag.chain = MagicMock()
    rag.chain.invoke.return_value = (
        '{"answer":"Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",'
        '"citation_ids":["c1"],"insufficient_context":false}'
    )

    sec = SecurityContext(actor_id="sv01", tenant_id="utc_k67", roles=("student",))
    res = rag.query("Điểm F là gì?", security_context=sec, return_trace=True)

    assert res["status"] == "answered"
    assert len(res["trace_id"]) == 32
    spans = res["trace_spans"]
    span_names = [s["name"] for s in spans]
    assert "RAG Request" in span_names
    assert "Retrieval & Security" in span_names
    assert "Generation" in span_names
    assert "Response Validation" in span_names

    root_id = spans[0]["span_id"]
    for child in spans[1:]:
        assert child["parent_span_id"] == root_id
        assert child["duration_ms"] >= 0.0

    summary = metrics.summary()
    assert "RAG Request" in summary["stage_latencies"]
    assert summary["stage_latencies"]["Generation"]["count"] == 1


def test_chain_records_token_usage_from_ai_message():
    import json
    from unittest.mock import MagicMock

    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage

    from student_handbook_rag.chain import StudentHandbookRAG

    doc = Document(
        page_content="Sinh viên đạt điểm F khi điểm tổng kết dưới 4,0.",
        metadata={"chunk_id": "c1", "document": "sotaysvk67.pdf", "page": 10},
    )
    retriever = MagicMock()
    retriever.retrieve.return_value = [(doc, 0.9)]
    rag = StudentHandbookRAG(retriever=retriever, llm=MagicMock(), query_planner=None)
    rag.chain = MagicMock()
    rag.chain.invoke.return_value = AIMessage(
        content=json.dumps(
            {
                "answer": "Sinh viên đạt điểm F khi điểm tổng kết dưới 4,0.",
                "citation_ids": ["c1"],
                "insufficient_context": False,
            }
        ),
        usage_metadata={"input_tokens": 120, "output_tokens": 25, "total_tokens": 145},
    )

    result = rag.query("Khi nào nhận điểm F?")
    assert result["status"] == "answered"
    summary = rag.metrics.summary()
    assert summary["total_input_tokens"] == 120
    assert summary["total_output_tokens"] == 25


def test_api_metrics_endpoint():
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from student_handbook_rag.api import create_app

    engine = MagicMock()
    engine.metrics = ObservabilityMetrics()
    engine.metrics.record_tokens(40, 10)
    with TestClient(
        create_app(lambda: engine, lambda: None, lambda _: None), base_url="http://127.0.0.1"
    ) as client:
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert resp.json()["total_input_tokens"] == 40
        assert resp.json()["total_output_tokens"] == 10

import pytest
from langchain_core.documents import Document

from student_handbook_rag.chunking import (
    chunk_documents,
    evaluate_chunk_intrinsic_metrics,
    profile_documents,
    select_adaptive_strategy,
)


def _sample_structured_docs() -> list[Document]:
    text = (
        "PHẦN 1. QUY CHẾ ĐÀO TẠO\n\n"
        "Chương I. Đánh giá học phần\n\n"
        "Điều 9. Đánh giá và tính điểm học phần\n"
        "Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và phải nhận điểm F.\n\n"
        "- Điểm F quy đổi sang thang điểm 4 là 0.\n"
        "- Điểm F+ quy đổi sang thang điểm 4 là 0,5.\n"
        "- Điểm A+ đạt từ 9,5 đến 10 theo thang điểm 10.\n"
        "- Sinh viên được đăng ký học lại các học phần đạt điểm D, D+, C, C+ để cải thiện điểm.\n\n"
        "Điều 10. Điều kiện dự thi\n"
        "Sinh viên phải tham dự tối thiểu 80% số giờ lên lớp của học phần để đủ điều kiện dự thi.\n"
    )
    return [
        Document(
            page_content=text,
            metadata={
                "document": "handbook.pdf",
                "source": "handbook.pdf",
                "source_type": "pdf",
                "page": 10,
                "book_page": 8,
            },
        )
    ]


@pytest.mark.parametrize(
    "strategy",
    ["baseline", "recursive_paragraph", "hierarchical", "parent_child", "adaptive"],
)
def test_all_chunking_strategies_produce_valid_deterministic_chunks(strategy):
    docs = _sample_structured_docs()
    res1 = chunk_documents(docs, strategy=strategy)
    res2 = chunk_documents(docs, strategy=strategy)

    assert len(res1.child_chunks) >= 1
    assert [c.metadata["chunk_id"] for c in res1.child_chunks] == [
        c.metadata["chunk_id"] for c in res2.child_chunks
    ]
    assert [c.metadata["content_hash"] for c in res1.child_chunks] == [
        c.metadata["content_hash"] for c in res2.child_chunks
    ]
    for chunk in res1.child_chunks:
        for val in chunk.metadata.values():
            assert isinstance(val, (str, int, float, bool))


def test_parent_child_chunking_links_children_to_parents():
    docs = _sample_structured_docs()
    res = chunk_documents(
        docs,
        strategy="parent_child",
        child_size=180,
        child_overlap=20,
        parent_size=600,
    )
    assert len(res.parent_chunks) >= 1
    assert len(res.child_chunks) > len(res.parent_chunks)

    parent_ids = {p.metadata["chunk_id"] for p in res.parent_chunks}
    for child in res.child_chunks:
        assert child.metadata["chunk_level"] == "child"
        assert child.metadata["parent_id"] in parent_ids
        assert child.metadata["token_estimate"] > 0
        assert child.metadata["char_end"] >= child.metadata["char_start"]


def test_adaptive_strategy_selects_parent_child_for_structured_docs():
    docs = _sample_structured_docs() * 3
    strategy, profile = select_adaptive_strategy(docs)
    assert profile.heading_count >= 3
    assert strategy == "parent_child"


def test_adaptive_strategy_selects_recursive_paragraph_for_plain_prose():
    prose = (
        "Trường Đại học Giao thông vận tải có lịch sử hình thành lâu đời tại Hà Nội.\n\n"
        "Sinh viên theo học tại trường được tiếp cận nhiều phòng thí nghiệm hiện đại và thư viện số.\n\n"
    ) * 15
    docs = [
        Document(
            page_content=prose, metadata={"document": "prose.txt", "source_type": "txt", "page": 1}
        )
    ]
    strategy, profile = select_adaptive_strategy(docs)
    assert profile.heading_count == 0
    assert strategy == "recursive_paragraph"


def test_intrinsic_metrics_range_and_dangling_reference_detection():
    good = Document(
        page_content="Điều 9. Sinh viên đạt điểm F phải học lại học phần này.",
        metadata={"section_path": "PHẦN 1 > Điều 9"},
    )
    dangling = Document(
        page_content="quy định chi tiết như sau:",
        metadata={"section_path": "PHẦN 1 > Điều 9"},
    )
    metrics_good = evaluate_chunk_intrinsic_metrics([good], min_chars=10, max_chars=500)
    metrics_bad = evaluate_chunk_intrinsic_metrics([dangling], min_chars=10, max_chars=500)

    assert metrics_good.references_completeness == 1.0
    assert metrics_bad.references_completeness == 0.0
    assert metrics_good.composite_score > metrics_bad.composite_score
    assert profile_documents([]).total_chars == 0

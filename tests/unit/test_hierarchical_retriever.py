import pytest
from langchain_core.documents import Document

from student_handbook_rag.retriever import HierarchicalRetriever


def _make_parent_child_fixture():
    parent = Document(
        page_content=(
            "Điều 9. Đánh giá học phần\n"
            "- Điểm F quy đổi sang thang điểm 4 là 0.\n"
            "- Điểm F+ quy đổi sang thang điểm 4 là 0,5.\n"
            "- Sinh viên học lại học phần điểm D, D+, C, C+."
        ),
        metadata={
            "document": "sotaysvk67.pdf",
            "page": 20,
            "book_page": 18,
            "section": "Điều 9",
            "chunk_id": "sotaysvk67_p20_P0001",
            "chunk_level": "parent",
        },
    )
    child1 = Document(
        page_content="Điểm F quy đổi sang thang điểm 4 là 0.",
        metadata={
            "document": "sotaysvk67.pdf",
            "page": 20,
            "book_page": 18,
            "section": "Điều 9",
            "chunk_id": "sotaysvk67_p20_c0001",
            "parent_id": "sotaysvk67_p20_P0001",
            "element_type": "paragraph",
        },
    )
    child2 = Document(
        page_content="Điểm F+ quy đổi sang thang điểm 4 là 0,5.",
        metadata={
            "document": "sotaysvk67.pdf",
            "page": 20,
            "book_page": 18,
            "section": "Điều 9",
            "chunk_id": "sotaysvk67_p20_c0002",
            "parent_id": "sotaysvk67_p20_P0001",
            "element_type": "paragraph",
        },
    )
    other = Document(
        page_content="Thư viện trường mở cửa từ thứ 2 đến thứ 6 hàng tuần.",
        metadata={
            "document": "sotaysvk67.pdf",
            "page": 50,
            "book_page": 48,
            "section": "Thư viện",
            "chunk_id": "sotaysvk67_p50_c0003",
            "parent_id": "",
            "element_type": "paragraph",
        },
    )
    return [child1, child2, other], [parent]


def test_auto_merge_replaces_sibling_children_with_parent():
    children, parents = _make_parent_child_fixture()
    retriever = HierarchicalRetriever(
        child_documents=children,
        parent_documents=parents,
        k=3,
        auto_merge_threshold=2,
        expand_list_or_table=False,
    )
    results = retriever.retrieve("điểm F và F+ quy đổi thang điểm 4")
    ids = [doc.metadata["chunk_id"] for doc, _ in results]
    assert "sotaysvk67_p20_P0001" in ids
    assert "sotaysvk67_p20_c0001" not in ids
    assert "sotaysvk67_p20_c0002" not in ids


def test_single_list_child_expands_to_parent():
    children, parents = _make_parent_child_fixture()
    children[0].metadata["element_type"] = "list"
    retriever = HierarchicalRetriever(
        child_documents=[children[0], children[2]],
        parent_documents=parents,
        k=2,
        auto_merge_threshold=2,
        expand_list_or_table=True,
    )
    results = retriever.retrieve("điểm F quy đổi")
    assert results[0][0].metadata["chunk_id"] == "sotaysvk67_p20_P0001"


def test_hierarchical_retriever_validates_k():
    children, parents = _make_parent_child_fixture()
    with pytest.raises(ValueError):
        HierarchicalRetriever(child_documents=children, parent_documents=parents, k=0)
    retriever = HierarchicalRetriever(child_documents=children, parent_documents=parents, k=2)
    with pytest.raises(ValueError):
        retriever.retrieve("điểm F", k=True)

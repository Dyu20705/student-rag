import pytest
from langchain_core.documents import Document

from student_handbook_rag.ranking import (
    CrossEncoderHttpReranker,
    HeuristicCrossTermReranker,
    QueryEmbeddingCache,
    QueryProcessor,
    reciprocal_rank_fusion,
)
from student_handbook_rag.retriever import HierarchicalRetriever, build_reranker


def test_reciprocal_rank_fusion_merges_and_deduplicates():
    d1 = Document(page_content="doc1", metadata={"chunk_id": "c1"})
    d2 = Document(page_content="doc2", metadata={"chunk_id": "c2"})
    d3 = Document(page_content="doc3", metadata={"chunk_id": "c3"})

    list_dense = [(d1, 0.9), (d2, 0.8)]
    list_bm25 = [(d2, 12.0), (d3, 9.0)]

    fused = reciprocal_rank_fusion([list_dense, list_bm25], rrf_k=60)
    ids = [doc.metadata["chunk_id"] for doc, _ in fused]
    # c2 appears in both lists (rank 2 + rank 1) so it must rank first.
    assert ids[0] == "c2"
    assert set(ids) == {"c1", "c2", "c3"}


def test_weighted_rrf_respects_weights():
    d1 = Document(page_content="doc1", metadata={"chunk_id": "c1"})
    d2 = Document(page_content="doc2", metadata={"chunk_id": "c2"})
    fused = reciprocal_rank_fusion(
        [[(d1, 1.0)], [(d2, 1.0)]],
        weights=[0.2, 0.8],
        rrf_k=60,
    )
    assert fused[0][0].metadata["chunk_id"] == "c2"


def test_heuristic_reranker_promotes_exact_technical_and_article_match():
    reranker = HeuristicCrossTermReranker()
    noisy = Document(
        page_content="Quy định chung về điểm số và học phần của sinh viên.",
        metadata={"chunk_id": "c1", "section_path": "Điều 5"},
    )
    exact = Document(
        page_content="Điều 9: điểm F+ quy đổi sang thang điểm 4 là 0,5.",
        metadata={"chunk_id": "c2", "section_path": "Điều 9", "article": "Điều 9"},
    )

    ranked = reranker.rerank(
        "Điều 9 điểm F+ thang điểm 4 là bao nhiêu?", [(noisy, 0.5), (exact, 0.4)]
    )
    assert ranked[0][0].metadata["chunk_id"] == "c2"
    assert ranked[0][1] > ranked[1][1]


def test_cross_encoder_http_reranker_falls_back_when_unreachable():
    reranker = CrossEncoderHttpReranker(
        endpoint_url="http://127.0.0.1:59999/rerank",
        timeout=0.2,
    )
    d1 = Document(page_content="Thông tin thư viện", metadata={"chunk_id": "c1"})
    d2 = Document(page_content="Điểm F+ quy đổi là 0,5", metadata={"chunk_id": "c2"})
    ranked = reranker.rerank("điểm F+ quy đổi", [(d1, 0.1), (d2, 0.1)])
    assert ranked[0][0].metadata["chunk_id"] == "c2"


def test_query_processor_and_embedding_cache():
    processed = QueryProcessor.process("  Theo Điều 9, điểm F+ hay Qwen3-Reranker-0.6B?  ")
    assert processed.article_hint == "Điều 9"
    assert "qwen3-reranker-0.6b" in processed.exact_tokens

    cache = QueryEmbeddingCache(max_size=2)
    cache.put("qwen3", "q1", [0.1, 0.2])
    cache.put("qwen3", "q2", [0.3, 0.4])
    assert cache.get("qwen3", "q1") == [0.1, 0.2]
    cache.put("qwen3", "q3", [0.5, 0.6])
    # q2 was least recently used after q1 was accessed.
    assert cache.get("qwen3", "q2") is None
    assert len(cache) == 2


def test_hierarchical_retriever_reranks_children_before_parent_expansion():
    parent = Document(
        page_content="Điều 9. Quy đổi điểm\nĐiểm F là 0.\nĐiểm F+ là 0,5.",
        metadata={"chunk_id": "p1", "chunk_level": "parent", "page": 20},
    )
    c1 = Document(
        page_content="Điểm F là 0.",
        metadata={"chunk_id": "c1", "parent_id": "p1", "element_type": "list"},
    )
    c2 = Document(
        page_content="Thư viện mở cửa lúc 7h.",
        metadata={"chunk_id": "c2", "parent_id": "", "element_type": "paragraph"},
    )
    retriever = HierarchicalRetriever(
        child_documents=[c1, c2],
        parent_documents=[parent],
        k=2,
        fusion_mode="rrf",
        reranker=build_reranker("heuristic"),
    )
    results = retriever.retrieve("điểm F")
    assert results[0][0].metadata["chunk_id"] == "p1"
    with pytest.raises(ValueError):
        build_reranker("invalid_mode")

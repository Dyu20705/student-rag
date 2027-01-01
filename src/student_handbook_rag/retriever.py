"""Dedicated Baseline Retriever for Student Handbook RAG.
Encapsulates dense top-k similarity retrieval, score tracking, and debug formatting.
"""

import re
from collections import Counter

from langchain_chroma import Chroma
from langchain_core.documents import Document

from student_handbook_rag.config import (
    FUSION_MODE,
    MAX_RETRIEVAL_K,
    RERANK_CANDIDATES,
    RERANKER_MODE,
    RERANKER_MODEL,
    RERANKER_URL,
    RETRIEVAL_K,
    RRF_K,
)
from student_handbook_rag.lexical import LexicalIndex
from student_handbook_rag.ranking import (
    BaseReranker,
    CrossEncoderHttpReranker,
    HeuristicCrossTermReranker,
    QueryProcessor,
    reciprocal_rank_fusion,
)
from student_handbook_rag.vectorstore import build_vector_store, similarity_search_with_scores


class BaselineRetriever:
    """Queries ChromaDB with dense top-k similarity and optional page-continuation expansion."""

    def __init__(self, vector_db: Chroma | None = None, k: int = RETRIEVAL_K):
        if not 1 <= k <= MAX_RETRIEVAL_K:
            raise ValueError("k must be between 1 and 10")
        self.vector_db = vector_db if vector_db is not None else build_vector_store(load_only=True)
        self.k = k
        records = self.vector_db.get(include=["documents", "metadatas"])
        documents = [
            Document(page_content=text, metadata=metadata)
            for text, metadata in zip(records["documents"], records["metadatas"], strict=True)
        ]
        self.lexical = LexicalIndex(documents)
        self._chunks = {
            (
                doc.metadata.get("source", doc.metadata.get("document")),
                doc.metadata["chunk_index"],
            ): doc
            for doc in documents
            if isinstance(doc.metadata.get("chunk_index"), int)
        }

    def retrieve(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """Retrieves top-k relevant documents with their similarity scores.

        Returns:
            List of (Document, score) tuples.
        """
        top_k = k if k is not None else self.k
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or not 1 <= top_k <= MAX_RETRIEVAL_K
        ):
            raise ValueError("k must be between 1 and 10")
        if not query or not query.strip():
            return []
        dense = similarity_search_with_scores(self.vector_db, query.strip(), k=max(5, top_k))
        lexical = self.lexical.search(query, max(5, top_k))
        # Preserve the measured top-three dense recall. Reserve the next two
        # context slots for lexical matches, useful for app names/abbreviations.
        candidates = dense[:3] + lexical[:2] + dense[3:] + lexical[2:]
        selected, seen = [], set()
        for doc, _ in candidates:
            identity = doc.metadata["chunk_id"]
            if identity not in seen:
                seen.add(identity)
                selected.append((doc, float(len(selected) + 1)))
            if len(selected) == top_k:
                break
        return selected

    def complete_page_bullets(
        self, selected: list[tuple[Document, float]]
    ) -> list[tuple[Document, float]]:
        """Appends at most two adjacent chunks when a bullet list crosses a PDF page.

        Generation uses this context; retrieval metrics still score the original
        ranked candidates. Keep the next page's own citation ID and page metadata.
        """
        expanded = []
        added = 0
        seen = {doc.metadata.get("chunk_id") for doc, _ in selected}
        chunks = getattr(self, "_chunks", {})
        for doc, _ in selected:
            expanded.append((doc, float(len(expanded) + 1)))
            meta = doc.metadata
            index, page = meta.get("chunk_index"), meta.get("page")
            if added == 2 or not isinstance(index, int) or not isinstance(page, int):
                continue
            following = chunks.get((meta.get("source", meta.get("document")), index + 1))
            if (
                following is None
                or following.metadata.get("page") != page + 1
                or following.metadata.get("chunk_id") in seen
                or not re.match(r"^[+•-]\s", following.page_content.lstrip())
            ):
                continue
            expanded.append((following, float(len(expanded) + 1)))
            seen.add(following.metadata["chunk_id"])
            added += 1
        return expanded

    def retrieve_documents(self, query: str, k: int | None = None) -> list[Document]:
        """Retrieves top-k documents without scores for standard LangChain interfaces."""
        scored_docs = self.retrieve(query, k=k)
        return [doc for doc, _ in scored_docs]

    @staticmethod
    def format_retrieval_debug(query: str, results: list[tuple[Document, float]]) -> str:
        """Formats retrieval results into structured debug text."""
        lines = [f"QUERY: '{query}'", f"FOUND {len(results)} CHUNKS:\n" + "=" * 50]
        for idx, (doc, score) in enumerate(results, start=1):
            meta = doc.metadata
            source = meta.get("source", "N/A")
            document = meta.get("document", "N/A")
            page = meta.get("page", "N/A")
            book_page = meta.get("book_page", "N/A")
            section = meta.get("section", "N/A")
            chunk_id = meta.get("chunk_id", "N/A")

            lines.append(f"RESULT #{idx}")
            lines.append(
                f"  Score:       {score:.4f} (retrieval rank; lower = earlier; not confidence)"
            )
            lines.append(f"  Document:    {document} (Path: {source})")
            lines.append(f"  PDF Page:    {page} (Book Page: {book_page})")
            lines.append(f"  Section:     {section}")
            lines.append(f"  Chunk ID:    {chunk_id}")
            lines.append(f"  Content:\n    {doc.page_content.strip()}")
            lines.append("-" * 50)
        return "\n".join(lines)


def build_reranker(mode: str = RERANKER_MODE) -> BaseReranker | None:
    """Constructs the configured reranker instance or None when disabled."""
    if mode == "none":
        return None
    if mode == "qwen3_http":
        return CrossEncoderHttpReranker(endpoint_url=RERANKER_URL, model=RERANKER_MODEL)
    if mode == "heuristic":
        return HeuristicCrossTermReranker()
    raise ValueError(f"Unsupported reranker mode: {mode}")


class HierarchicalRetriever:
    """Retrieves parent-child chunks using RRF fusion, child reranking, and auto-merge."""

    def __init__(
        self,
        vector_db: Chroma | None = None,
        *,
        child_documents: list[Document] | None = None,
        parent_documents: list[Document] | None = None,
        k: int = RETRIEVAL_K,
        auto_merge_threshold: int = 2,
        max_parent_chars: int = 2200,
        max_context_chars: int = 6500,
        expand_list_or_table: bool = True,
        fusion_mode: str = FUSION_MODE,
        rrf_k: int = RRF_K,
        fusion_weights: list[float] | None = None,
        reranker: BaseReranker | None = None,
        rerank_candidates: int = RERANK_CANDIDATES,
    ):
        if not 1 <= k <= MAX_RETRIEVAL_K:
            raise ValueError("k must be between 1 and 10")
        if auto_merge_threshold < 1:
            raise ValueError("auto_merge_threshold must be >= 1")

        self.k = k
        self.auto_merge_threshold = auto_merge_threshold
        self.max_parent_chars = max_parent_chars
        self.max_context_chars = max_context_chars
        self.expand_list_or_table = expand_list_or_table
        self.fusion_mode = fusion_mode
        self.rrf_k = rrf_k
        self.fusion_weights = fusion_weights
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

        if child_documents is not None:
            self.vector_db = vector_db
            docs = list(child_documents)
        else:
            self.vector_db = (
                vector_db if vector_db is not None else build_vector_store(load_only=True)
            )
            records = self.vector_db.get(include=["documents", "metadatas"])
            docs = [
                Document(page_content=text, metadata=metadata)
                for text, metadata in zip(records["documents"], records["metadatas"], strict=True)
            ]

        self.child_documents = docs
        self.lexical = LexicalIndex(docs)
        self.parent_store: dict[str, Document] = {
            doc.metadata["chunk_id"]: doc
            for doc in (parent_documents or [])
            if doc.metadata.get("chunk_id")
        }

    def retrieve_children(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """Retrieves child-level candidates via dense + BM25 and RRF fusion."""
        top_k = k if k is not None else self.k
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or not 1 <= top_k <= MAX_RETRIEVAL_K
        ):
            raise ValueError("k must be between 1 and 10")
        processed = QueryProcessor.process(query)
        if not processed.normalized:
            return []

        candidate_pool = max(top_k * 2, self.rerank_candidates if self.reranker else top_k * 2)
        lexical_hits = self.lexical.search(processed.normalized, candidate_pool)

        if self.vector_db is not None:
            dense_hits = similarity_search_with_scores(
                self.vector_db, processed.normalized, k=candidate_pool
            )
            if self.fusion_mode == "slot_legacy":
                merged = dense_hits[:3] + lexical_hits[:2] + dense_hits[3:] + lexical_hits[2:]
                selected: list[tuple[Document, float]] = []
                seen: set[str] = set()
                for doc, _ in merged:
                    cid = doc.metadata["chunk_id"]
                    if cid not in seen:
                        seen.add(cid)
                        selected.append((doc, float(len(selected) + 1)))
                    if len(selected) == candidate_pool:
                        break
                return selected
            weights = (
                self.fusion_weights
                if self.fusion_mode == "weighted_rrf" and self.fusion_weights is not None
                else [1.0, 1.0]
            )
            return reciprocal_rank_fusion(
                [dense_hits, lexical_hits],
                weights=weights,
                rrf_k=self.rrf_k,
                top_n=candidate_pool,
            )

        if self.fusion_mode in {"rrf", "weighted_rrf"}:
            return reciprocal_rank_fusion(
                [lexical_hits],
                weights=[1.0],
                rrf_k=self.rrf_k,
                top_n=candidate_pool,
            )
        return lexical_hits[:candidate_pool]

    def auto_merge_parents(
        self,
        child_results: list[tuple[Document, float]],
        k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """Merges sibling children into parent chunks when threshold or list/table rules trigger."""
        top_k = k if k is not None else self.k
        if not child_results:
            return []

        parent_counts = Counter(
            doc.metadata.get("parent_id", "")
            for doc, _ in child_results
            if doc.metadata.get("parent_id")
        )

        merged: list[tuple[Document, float]] = []
        seen_ids: set[str] = set()
        total_chars = 0

        for doc, _ in child_results:
            pid = str(doc.metadata.get("parent_id", "") or "")
            elem_type = str(doc.metadata.get("element_type", ""))
            parent_doc = self.parent_store.get(pid) if pid else None

            should_merge = (
                parent_doc is not None
                and len(parent_doc.page_content) <= self.max_parent_chars
                and (
                    parent_counts[pid] >= self.auto_merge_threshold
                    or (self.expand_list_or_table and elem_type in {"list", "table_like"})
                )
            )

            chosen = parent_doc if should_merge and parent_doc is not None else doc
            chosen_id = str(chosen.metadata.get("chunk_id", ""))
            if chosen_id in seen_ids:
                continue

            # Respect context budget while always keeping at least one top hit.
            if merged and total_chars + len(chosen.page_content) > self.max_context_chars:
                if chosen is parent_doc and doc.metadata.get("chunk_id") not in seen_ids:
                    chosen = doc
                    chosen_id = str(doc.metadata.get("chunk_id", ""))
                else:
                    continue

            seen_ids.add(chosen_id)
            total_chars += len(chosen.page_content)
            merged.append((chosen, float(len(merged) + 1)))
            if len(merged) == top_k:
                break

        return merged

    def retrieve(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """Retrieves child chunks, reranks children first, then applies Auto-Merge."""
        top_k = k if k is not None else self.k
        child_results = self.retrieve_children(query, k=top_k)
        if self.reranker is not None and child_results:
            child_results = self.reranker.rerank(
                query,
                child_results[: self.rerank_candidates],
                top_n=max(top_k * 2, 10),
            )
        return self.auto_merge_parents(child_results, k=top_k)

    def retrieve_documents(self, query: str, k: int | None = None) -> list[Document]:
        """Retrieves top-k documents without scores for LangChain interfaces."""
        return [doc for doc, _ in self.retrieve(query, k=k)]

    @staticmethod
    def format_retrieval_debug(query: str, results: list[tuple[Document, float]]) -> str:
        """Formats hierarchical retrieval results for CLI inspection."""
        return BaselineRetriever.format_retrieval_debug(query, results)

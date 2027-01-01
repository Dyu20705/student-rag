"""Hybrid fusion (RRF), cross-encoder reranking, query processing, and caching."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

import httpx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_ARTICLE_QUERY_RE = re.compile(r"\bĐiều\s+([0-9]+)\b", re.IGNORECASE)
_CHAPTER_QUERY_RE = re.compile(r"\bChương\s+([IVXLCDM0-9]+)\b", re.IGNORECASE)
_TECH_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._+/-][a-zA-Z0-9]+)+|[0-9]+(?:[.,][0-9]+)?")


@dataclass(frozen=True)
class ProcessedQuery:
    """Holds a normalized query with extracted structural intent and technical tokens."""

    original: str
    normalized: str
    article_hint: str
    chapter_hint: str
    exact_tokens: tuple[str, ...]


class QueryProcessor:
    """Normalizes user queries and extracts structural metadata hints."""

    @staticmethod
    def process(query: str) -> ProcessedQuery:
        """Normalizes Unicode (NFC), extracts article/chapter hints and technical identifiers."""
        raw = query or ""
        normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFC", raw)).strip()
        article_match = _ARTICLE_QUERY_RE.search(normalized)
        chapter_match = _CHAPTER_QUERY_RE.search(normalized)
        exact_tokens = tuple(
            dict.fromkeys(m.group(0).lower() for m in _TECH_TOKEN_RE.finditer(normalized))
        )
        return ProcessedQuery(
            original=raw,
            normalized=normalized,
            article_hint=f"Điều {article_match.group(1)}" if article_match else "",
            chapter_hint=f"Chương {chapter_match.group(1)}" if chapter_match else "",
            exact_tokens=exact_tokens,
        )


class QueryEmbeddingCache:
    """Caches query embeddings in a bounded LRU map to avoid recomputing repeated queries."""

    def __init__(self, max_size: int = 256):
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self.max_size = max_size
        self._store: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

    def get(self, model: str, query: str) -> list[float] | None:
        """Returns cached embedding vector if present and refreshes LRU position."""
        key = (model, query)
        vec = self._store.get(key)
        if vec is not None:
            self._store.move_to_end(key)
        return vec

    def put(self, model: str, query: str, vector: list[float]) -> None:
        """Stores an embedding vector and evicts the least recently used entry if full."""
        key = (model, query)
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = list(vector)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Document, float]]],
    *,
    weights: list[float] | None = None,
    rrf_k: int = 60,
    top_n: int | None = None,
) -> list[tuple[Document, float]]:
    """Fuses multiple ranked document lists using standard or weighted RRF.

    Each document receives sum_i(weight_i / (rrf_k + rank_i)) where rank_i is 1-based.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    resolved_weights = weights if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}
    first_seen_order: dict[str, int] = {}

    for list_idx, docs in enumerate(ranked_lists):
        weight = resolved_weights[list_idx]
        if weight <= 0:
            continue
        seen_in_list: set[str] = set()
        for rank, (doc, _) in enumerate(docs, start=1):
            doc_id = str(doc.metadata.get("chunk_id") or id(doc))
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = doc
                first_seen_order[doc_id] = len(first_seen_order)
            scores[doc_id] = scores.get(doc_id, 0.0) + (weight / (rrf_k + rank))

    fused_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], first_seen_order[cid]),
    )
    if top_n is not None:
        fused_ids = fused_ids[:top_n]
    return [(docs_by_id[cid], round(scores[cid], 6)) for cid in fused_ids]


class BaseReranker(Protocol):
    """Defines the protocol for query-document relevance rerankers."""

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_n: int | None = None,
    ) -> list[tuple[Document, float]]:
        """Scores and reorders candidate documents for the given query."""
        ...


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


class HeuristicCrossTermReranker:
    """Reranks candidates using zero-dependency cross-term heuristics for CPU/offline runs.

    Combines exact phrase match, accent-preserved & folded term coverage,
    technical token / article hint match, and term proximity with prior RRF rank.
    """

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())

    def score_pair(
        self, processed: ProcessedQuery, doc: Document, prior_score: float = 0.0
    ) -> float:
        """Computes fine-grained relevance score for a (query, document) pair."""
        content = doc.page_content or ""
        content_nfc = unicodedata.normalize("NFC", content).casefold()
        q_tokens = self._tokenize(processed.normalized)
        if not q_tokens or not content_nfc:
            return prior_score

        doc_tokens = self._tokenize(content)
        doc_token_set = set(doc_tokens)
        q_token_set = set(q_tokens)

        # 1. Exact accent-preserved term coverage
        exact_cov = len(q_token_set & doc_token_set) / len(q_token_set)

        # 2. Accent-folded coverage (helps with unaccented queries or minor OCR drift)
        q_fold = {_strip_accents(t) for t in q_token_set}
        d_fold = {_strip_accents(t) for t in doc_token_set}
        fold_cov = len(q_fold & d_fold) / len(q_fold) if q_fold else 0.0

        # 3. Exact bigram phrase overlap
        q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}
        d_bigrams = {f"{doc_tokens[i]} {doc_tokens[i + 1]}" for i in range(len(doc_tokens) - 1)}
        bigram_cov = (len(q_bigrams & d_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

        # 4. Technical identifier / number match
        tech_bonus = 0.0
        if processed.exact_tokens:
            hits = sum(1 for tok in processed.exact_tokens if tok in content_nfc)
            tech_bonus = hits / len(processed.exact_tokens)

        # Structural hint match (article / chapter).
        struct_bonus = 0.0
        section_text = (
            f"{doc.metadata.get('section_path', '')} {doc.metadata.get('article', '')}".casefold()
        )
        if processed.article_hint and processed.article_hint.casefold() in (
            section_text + " " + content_nfc
        ):
            struct_bonus += 0.25
        if processed.chapter_hint and processed.chapter_hint.casefold() in (
            section_text + " " + content_nfc
        ):
            struct_bonus += 0.15

        # Preserve bounded RRF/BM25 prior while letting exact phrase/article matches break ties.
        return round(
            0.35 * min(1.0, prior_score * 15.0)
            + 0.15 * exact_cov
            + 0.05 * fold_cov
            + 0.25 * bigram_cov
            + 0.25 * tech_bonus
            + struct_bonus,
            6,
        )

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_n: int | None = None,
    ) -> list[tuple[Document, float]]:
        """Reorders candidate chunks by fine-grained query-passage relevance."""
        if not candidates:
            return []
        processed = QueryProcessor.process(query)
        scored = [
            (idx, doc, self.score_pair(processed, doc, prior))
            for idx, (doc, prior) in enumerate(candidates)
        ]
        scored.sort(key=lambda item: (-item[2], item[0]))
        ordered = [(doc, score) for _, doc, score in scored]
        return ordered[:top_n] if top_n is not None else ordered


class CrossEncoderHttpReranker:
    """Reranks candidates via HTTP calls to a local cross-encoder service.

    Expects a JSON POST endpoint accepting {"model", "query", "documents", "top_n"}
    and returning {"results": [{"index": int, "relevance_score": float}, ...]}.
    Falls back to HeuristicCrossTermReranker when the service is unreachable.
    """

    def __init__(
        self,
        endpoint_url: str,
        model: str = "Qwen/Qwen3-Reranker-0.6B",
        timeout: float = 30.0,
        fallback: BaseReranker | None = None,
    ):
        self.endpoint_url = endpoint_url
        self.model = model
        self.timeout = timeout
        self.fallback = fallback or HeuristicCrossTermReranker()

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_n: int | None = None,
    ) -> list[tuple[Document, float]]:
        """Reranks candidates via local HTTP cross-encoder with deterministic fallback."""
        if not candidates:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": [doc.page_content for doc, _ in candidates],
            "top_n": top_n or len(candidates),
        }
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                response = client.post(self.endpoint_url, json=payload)
                response.raise_for_status()
                data = response.json()
            results = data.get("results", [])
            ranked: list[tuple[Document, float]] = []
            seen: set[int] = set()
            for item in results:
                idx = int(item["index"])
                if 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    score = float(item.get("relevance_score", item.get("score", 0.0)))
                    ranked.append((candidates[idx][0], score))
            if ranked:
                return ranked[:top_n] if top_n is not None else ranked
        except Exception as exc:
            logger.warning("cross_encoder_rerank_fallback error_type=%s", type(exc).__name__)
        return self.fallback.rerank(query, candidates, top_n=top_n)

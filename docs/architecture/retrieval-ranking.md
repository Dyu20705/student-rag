# Retrieval & Ranking Architecture (2027)

## 1. Overview & Stack Decision

Following the 2027 Retrieval & Ranking evaluation, the target local-first stack separates **Candidate Retrieval (Recall)** from **Fine-Grained Ranking (Precision)** and **Context Expansion**:

```text
User Query
  -> QueryProcessor (normalization, Vietnamese/technical token handling, article/section intent)
  -> Dual Retrieval:
       1. Dense Retrieval (Qwen3-Embedding-0.6B, 1024-d, cached query embeddings)
       2. Lexical Retrieval (BM25 with accent-preserving + identifier tokenization)
  -> Hybrid Fusion: Reciprocal Rank Fusion (RRF / Weighted RRF, k=60)
  -> Child-Level Reranking: Qwen3-Reranker-0.6B (or HeuristicCrossTermReranker offline fallback)
  -> Parent Expansion / Auto-Merge (HierarchicalRetriever)
  -> Generation-ready Evidence (bounded context budget + verified citation IDs)
```

### Two-Tier Stack Policy
- **Best Practical Stack (Default, Apache 2.0 / MIT)**: `Qdrant` (or embedded `Chroma` fallback) + `Qwen3-Embedding-0.6B` + `BM25` + `RRF` + `Qwen3-Reranker-0.6B`.
- **Quality-Ceiling Stack (Optional Research Benchmark)**: `Jina Embeddings v5 Small` / `Jina Reranker v3.5` (CC BY-NC 4.0) or `BGE-M3` (MIT, multi-vector/sparse) — benchmarked separately before any license/resource trade-off.

## 2. Interfaces & Modules

### 2.1. `ranking.py`
- `reciprocal_rank_fusion(ranked_lists, weights=None, rrf_k=60)`: Merges heterogeneous dense and lexical rankings using $\sum_i \frac{w_i}{k + \text{rank}_i}$, deduplicating by `chunk_id`.
- `BaseReranker`: Protocol with `rerank(query, candidates, top_n) -> list[tuple[Document, float]]`.
- `CrossEncoderHttpReranker`: Calls a local HTTP reranker service (`Qwen3-Reranker-0.6B` via TEI/vLLM/Ollama-compatible `/rerank` endpoint) with loopback-first SSRF protection, bounded timeouts, and automatic fallback.
- `HeuristicCrossTermReranker`: Zero-dependency, deterministic fine-grained scorer (exact phrase, Vietnamese term coverage, identifier/number match, proximity) for CPU-only / offline environments.
- `QueryProcessor` & `QueryEmbeddingCache`: Normalizes queries, extracts structural intent (e.g., `Điều N`), and caches query vectors in a bounded LRU cache.

### 2.2. `qdrant_store.py`
- Lightweight Qdrant HTTP/client adapter (`RAG_VECTOR_BACKEND=qdrant`, default `chroma` for zero-dependency backward compatibility).
- Supports collection creation (1024-d cosine dense vectors + payload indexes) and dense/hybrid search via local Qdrant (`127.0.0.1:6333`).

### 2.3. `retriever.py` (`HierarchicalRetriever`)
- Performs hybrid child retrieval (`Dense` + `BM25`), fuses via `RRF` / `Weighted RRF`, reranks **child chunks first** (top 40–60 candidates), and then applies `auto_merge_parents()` + context budget enforcement.

## 3. Model Lifecycle & 16 GB RAM Optimization

1. **Decoupled ingestion vs. query**: Document embeddings are pre-computed in batches during `utc-ingest`.
2. **Child-first reranking**: Only top `RERANK_CANDIDATES` (default `40`) child chunks are passed to the reranker before parent expansion, avoiding long-context cross-encoder overhead.
3. **Query embedding cache**: Bounded LRU cache avoids re-embedding repeated queries.
4. **Graceful fallback**: If the external HTTP reranker is unavailable, `CrossEncoderHttpReranker` falls back cleanly to `HeuristicCrossTermReranker` and logs a warning without failing queries.

## 4. Benchmark Matrix & Acceptance Criteria

`scripts/evaluate_retrieval.py` evaluates:
- **A**: `baseline` slot heuristic (`BaselineRetriever` style)
- **B**: `bm25_only` (no rerank)
- **C**: `hybrid_rrf` (Child + BM25 + RRF, no rerank)
- **D**: `hybrid_rrf_rerank_automerge` (Child + BM25 + RRF + Reranker + Auto-Merge)

**Acceptance criteria**:
1. Config D improves or maintains `Recall@5`, `MRR@10`, and `nDCG@10` over Config A and Config B on `data/benchmark/evaluation_set.json`.
2. All existing unit/contract tests remain green (`0` regressions).
3. Remote non-loopback Qdrant/Reranker URLs are rejected unless explicitly opted in.

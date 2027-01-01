# Hierarchical & Adaptive Chunking Architecture

## 1. Motivation & Design Principles

Replacing fixed-size chunking (`RecursiveCharacterTextSplitter(600, 100)`) with naive semantic chunking is not cost-effective and does not preserve document structure. Following the 2025–2026 empirical findings (HiChunk, Adaptive Chunking, Multi-Objective Chunking), this upgrade introduces a **Structure-Aware Hierarchical Parent-Child + Adaptive Chunking** pipeline while keeping the `baseline` pipeline intact for paired benchmarking.

Key principles:
1. **Structure-aware boundaries**: Respect document hierarchy (`PHẦN -> Chương -> Điều -> Roman/Numbered sections -> Paragraphs/Lists/Tables`) and avoid splitting tables or list items arbitrarily.
2. **Parent-child decoupling**: Index small, focused **child chunks** for high-precision dense + lexical retrieval, while maintaining **parent chunks** (logical sections/articles or grouped blocks) for context expansion and **Auto-Merge** when multiple sibling children are retrieved.
3. **Adaptive strategy selection**: Select chunking strategy per document profile using structural density and 5 intrinsic chunk quality metrics (`BI`, `SC`, `ICC`, `DCC`, `RC`).
4. **Atomic publication**: Parent stores (`{collection_name}.parents.json`) are published atomically alongside the Chroma manifest so rollback and zero-downtime generation swaps remain intact.

## 2. Metadata Schema (`chunking.py`)

Every child and parent `Document` includes backward-compatible baseline fields (`document`, `source`, `page`, `book_page`, `chunk_id`, `chunk_index`, `section`, `content_hash`) plus hierarchical fields:

| Field | Type | Description |
| --- | --- | --- |
| `chunk_level` | `"child" \| "parent"` | Role in the two-level hierarchy. |
| `parent_id` | `str` | `chunk_id` of the enclosing parent chunk (empty for parent nodes). |
| `child_ids` | `str` | Comma-separated child `chunk_id`s on parent nodes (Chroma metadata compatible). |
| `section_path` | `str` | Breadcrumb path (`PHẦN > Chương > Điều`). |
| `element_type` | `str` | Primary structural type (`heading`, `paragraph`, `list`, `table_like`, `mixed`). |
| `char_start` | `int` | Start character offset within the source page/section text. |
| `char_end` | `int` | End character offset within the source page/section text. |
| `token_estimate` | `int` | Estimated token count (`~words * 1.35` for Vietnamese/mixed text). |
| `chunk_strategy` | `str` | Strategy that produced the chunk (`baseline`, `recursive_paragraph`, `hierarchical`, `parent_child`, `adaptive`). |

## 3. Retrieval & Auto-Merge Policy (`HierarchicalRetriever`)

1. **Hybrid child search**: Retrieve top-$k$ child candidates combining dense cosine similarity and `LexicalIndex` BM25 (preserving the measured top-3 dense + 2 lexical slot balance).
2. **Sibling Auto-Merge**: Group retrieved child chunks by `parent_id`. When at least `auto_merge_threshold` (default `2`) children share a `parent_id` and the parent's `char_count <= max_parent_chars` (default `2200`), replace those children with their parent chunk at the earliest retrieved rank.
3. **Parent Expansion (optional fallback)**: For single-child hits on `list` or `table_like` elements where `parent_id` exists and `expand_single_list_parent=True`, expand to the parent if within budget.
4. **Citation integrity**: Parent chunks carry their own deterministic `chunk_id` (`..._p{page}_P{idx:04d}`), `page`, `book_page`, and `section` metadata so `GroundedAnswer.citation_ids` validation in `chain.py` works unchanged.

## 4. Adaptive Chunking & 5 Intrinsic Metrics

`evaluate_chunk_intrinsic_metrics(chunks)` computes:
- **BI (Block Integrity)**: Fraction of chunks that do not split mid-sentence, mid-list-item, or mid-table-row.
- **SC (Size Compliance)**: Fraction of child chunks within `[min_chars, max_chars]`.
- **ICC (Intrachunk Cohesion)**: Structural/lexical cohesion within each chunk (adjacent sentence/line term overlap + single-section purity).
- **DCC (Document Contextual Coherence)**: Continuity of `section_path` and boundary transition smoothness across consecutive chunks.
- **RC (References Completeness)**: Fraction of chunks free of dangling cross-references or orphaned pronouns/headers.

`select_adaptive_strategy(documents)` inspects document format, heading density, list/table ratio, and length to select:
- Legal/academic structured docs (`PHẦN`/`Chương`/`Điều` or Markdown headings) -> `parent_child`
- Unstructured prose / plain text -> `recursive_paragraph`
- Short docs (`< 2000` chars) -> `hierarchical` (single-level structure-aware)

## 5. Benchmark Matrix & Acceptance Criteria

`scripts/evaluate_chunking.py` compares 5 configurations on `sotaysvk67.pdf` and `data/benchmark/evaluation_set.json`:
- **Config A**: `baseline` (`RecursiveCharacterTextSplitter(600, 100)`)
- **Config B**: `recursive_paragraph` (paragraph grouping)
- **Config C**: `hierarchical` (structure-aware blocks, no parent-child)
- **Config D**: `parent_child` (hierarchical child + parent store + Auto-Merge)
- **Config E**: `adaptive` (auto-selected strategy + Parent-Child + Auto-Merge)

**Acceptance criteria**:
1. Zero regression on existing 134 unit/contract tests.
2. Config D/E achieves higher or equal `BI`, `SC`, and `Recall@5` / `MRR` (lexical + page-aware retrieval) than Config A baseline without exceeding latency/index size budgets.
3. All chunk IDs, parent links, and hashes are 100% deterministic across runs.

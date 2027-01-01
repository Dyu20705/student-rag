# Document Ingestion Research Foundation

> **Scope note:** This document synthesizes research findings from R1–R6 and maps them to Student-RAG's local-first, resource-constrained architecture. It explicitly separates **Research findings**, **Engineering assumptions**, **Proposed design**, **Experiment results**, and **Unverified hypotheses**.

## 1. Literature Summary (R1–R6)

| Paper | Problem | Main finding | Relevant technique | Limitation | Student-RAG application |
|---|---|---|---|---|---|
| **R1: Meuschke et al. (2023)** ([arXiv:2303.09957](https://arxiv.org/abs/2303.09957)) | Choosing PDF extraction tools across tasks & domains | No single tool excels at all tasks: GROBID leads academic header/reference extraction, Adobe Extract leads tables, and all 10 tools struggle with lists, footers, and equations | Task-specific parser selection, footer/list noise filtering | Evaluated on academic arXiv papers (DocBank), not Vietnamese administrative handbooks | Reject GROBID as default; keep lightweight `pypdf` + `pdftotext` fallback with domain-specific footer removal and structure rules |
| **R2: Docling Technical Report (2024)** ([arXiv:2408.09869](https://arxiv.org/abs/2408.09869)) | Converting heterogeneous PDFs into structured JSON/Markdown locally | Combines DocLayNet layout analysis, TableFormer TSR, and optional OCR into `DoclingDocument` on commodity hardware | Unified structured document model, reading-order sorting, optional OCR | Adds heavy ML model/runtime dependencies (`docling`, `torch`/ONNX models) | Adopt the structured `Document -> Page -> Section/Block` data model; defer heavy Docling runtime to **P1** pending benchmark justification |
| **R3: DocLayNet (KDD 2022)** ([arXiv:2206.01062](https://arxiv.org/abs/2206.01062)) | Layout diversity across regulations, manuals, and reports | Defines 11 layout classes (`Section-header`, `List-item`, `Table`, `Page-header`, `Page-footer`, `Text`, etc.) | Distinguishing running headers/footers from structural headings and list items | Base COCO annotations lack explicit reading order; requires geometric post-processing | Separate running footers (`STSV * N`) from real headings; preserve `List-item` continuations across page boundaries |
| **R4: TableFormer (2022)** ([arXiv:2203.01017](https://arxiv.org/abs/2203.01017)) | Table structure recovery with spanning/multi-row headers | Transformer structure decoder + cell bbox decoder raises complex table TEDS from 88.7% to 95.0% and maps back to native PDF text | Preserving row/column header relationships instead of flattening tables to plain text | Requires vision/transformer inference per table crop | Defer TableFormer to **P1**; only trigger if corpus audit confirms high-value multi-column tables whose flattening hurts retrieval |
| **R5: Broder (1997) & Manku et al. (2007)** | Exact and near-duplicate detection at scale | Exact/canonical hashing is deterministic and zero-false-positive; shingling + MinHash/SimHash detect near-duplicates with tunable similarity thresholds | Level 1 exact SHA-256 (`source_sha256`), Level 2 canonicalized `content_sha256` | Near-duplicate similarity (e.g. 95% overlap) cannot distinguish legally distinct handbook revisions | Use Level 1 & Level 2 hashing in **P0**; never auto-merge/delete revisions by similarity; defer MinHash/SimHash to **P1** |
| **R6: W3C PROV-DM** ([w3.org/TR/prov-dm](https://www.w3.org/TR/prov-dm/)) | Data provenance and derivation lineage | Models provenance via `Entity` (source/revision/artifact/chunk), `Activity` (extraction/chunking), and `Agent` (parser/config) | Lightweight lineage IDs (`source_sha256`, `revision_id`, `parser_name`, `parser_version`, `parser_config_hash`) | Full PROV-DM graph storage is overkill for single-node local RAG | Embed minimal provenance fields in document/extraction/chunk metadata and atomic Chroma manifests |

## 2. Epistemic Separation

### Research Findings
- Academic-paper parsers (GROBID, CERMINE, Science Parse) are optimized for IMRAD headers and bibliographic citations, not Vietnamese university regulations (`PHẦN` / `Chương` / `Điều` / `Khoản` / `Điểm`).
- Flattening complex tables into plain text destroys row/column header associations (TableFormer, 2022).
- Layout-aware noise filtering (separating `Page-footer`/`Page-header` from `Section-header` and `List-item`) is essential for accurate reading order (DocLayNet, 2022).

### Engineering Assumptions
- The current primary corpus (`sotaysvk67.pdf`) is a programmatic PDF with an embedded UTF-8 text layer (no OCR required for P0).
- Local-first deployment must run within modest CPU/RAM budgets without mandatory PyTorch/vision model downloads.

### Proposed Design (P0)
- **Typed Ingestion Models & Validation**: Separate `LogicalDocument`, `SourceFile`, `DocumentRevision`, `ExtractionArtifact`, `ExtractedBlock`, and `Chunk` provenance; validate file existence, magic bytes/signature, size limits, page limits, encryption, and UTF-8 encoding before extraction.
- **Explicit Page Provenance**: Separate `pdf_page_index` (0-based), `pdf_page_number` (1-based), `printed_page_label` (extracted when detected), and `book_page_number` (only when a verified offset rule applies, never as a blind universal rule).
- **2-Level Deduplication**: Level 1 exact `source_sha256` + Level 2 normalized `content_sha256` (preserving numbers, dates, `Điều/Khoản/Điểm`, legal references). Near-duplicate detection (Level 3) reports candidates without auto-deleting revisions.
- **3-Layer Versioning**: Separate `source_revision_id` (source bytes), `extraction_revision_id` (parser + config hash), and `chunk_revision_id` (chunker settings) within the existing atomic manifest workflow.

### Experiment Results
- Recorded in [`docs/benchmark/ingestion-evaluation.md`](../benchmark/ingestion-evaluation.md) after running the baseline vs. P0 evaluation harness against gold annotations.

### Unverified Hypotheses (Deferred to P1)
- *Hypothesis 1*: Docling (`pypdfium` backend + TableFormer) improves retrieval on tabular handbook pages without exceeding acceptable local RAM/latency budgets. (Unverified; requires P1 comparative benchmark.)
- *Hypothesis 2*: MinHash/SimHash is needed once multi-year handbooks (`K67`, `K68`, revised editions) are ingested concurrently. (Unverified; current corpus has 1 PDF.)

# Document Ingestion Evaluation Report

## 1. Benchmark Setup

- **Corpus**: `data/raw/sotaysvk67.pdf` (`97` total PDF pages, `source_sha256`: `2ee1e3970b65cd36d8e6fe2e9e406965c4a20cc32b816a3b199341561dda208a`)
- **Gold annotations**: [`data/benchmark/ingestion_gold.json`](../../data/benchmark/ingestion_gold.json) (`8` manually verified pages covering cover/TOC/regulations/notes)
- **Command**: `.venv/bin/python scripts/evaluate_ingestion.py` (`chunk_size=600`, `chunk_overlap=100`)

## 2. Baseline vs. P0 (`v2.0.0`) Results

| Metric | Baseline (Pre-P0) | P0 (`loader.py v2.0.0`) | Notes |
| --- | --- | --- | --- |
| Empty/image pages detected | Silent skip | `partial_no_text` (`[1, 97]`) | Explicit warning recorded |
| `printed_page_label` accuracy | Fixed `page_num - 2` heuristic | `1.0000` (8/8 gold pages) | Extracted from `STSV * N` / `N * STSV` |
| Clause false-positive headings | `2` (`3. Nội dung...`, `7. Hiệu trưởng...`) | `0` | Lowercase clauses no longer overwrite `Điều` |
| Gold page `article` exact match / F1 | `0.0000` | `0.3333` | Page-level `article` retains the last `Điều` on multi-`Điều` pages; chunk-level tracks transitions |
| Distinct `PHẦN` / `Chương` / `Điều` | Single flat `section` string | `14` / `5` / `30` (`67` sections) | `section_coverage_ratio = 0.9969` |
| Chunk deduplication | `0` removed (`327` chunks) | `4` removed (`323` unique, `1.22%`) | Level-2 normalized `content_hash` |
| Determinism (2-pass IDs & hashes) | Not verified | `true` (100% identical) | Reproducible `chunk_id` & `content_hash` |
| Peak memory (`tracemalloc`) | `13.07 MB` (extract only) | `20.35 MB` (full 2-pass + chunking) | Local CPU, zero ML model downloads |
| Runtime (`load` / `chunk_dedup`) | `11.66s` (with `tracemalloc`) | `12.21s` / `88.29 ms` (~`1.52s` load without `tracemalloc`) | Bounded and offline |

## 3. Known Limitations & Remaining Errors

- **Multi-`Điều` page-level metadata**: When a single PDF page contains multiple `Điều` (e.g., `Điều 1` and `Điều 2` on page 10), page-level `article` reflects the final `Điều` on that page, while chunk-level `article` updates per chunk.
- **Tables & multi-column layouts**: `pypdf` flattens tables into plain text; `detect_block_type()` flags `table_like` heuristics only. Table-aware extraction (Docling/TableFormer) remains deferred to **P1**.
- **Scanned PDFs**: Pages `1` and `97` have no selectable text; OCR remains deferred to **P1**.

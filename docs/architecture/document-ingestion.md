# Document Ingestion Architecture

## 1. Pipeline Overview

The P0 ingestion pipeline upgrades `student_handbook_rag.loader` with typed validation, provenance tracking, hierarchical structure parsing, and 2-level deduplication while preserving existing atomic Chroma collection publication in `vectorstore.py`:

```text
Source (.pdf / .txt)
  -> validate_source_file()      [signature, size, page limit, encryption, UTF-8]
  -> SourceFileInfo              [source_sha256, source_id, page_count]
  -> load_pdf_pages / load_txt_pages
       - extract_printed_page_label()   [before footer stripping]
       - clean_page_text()              [running footer removal + whitespace norm]
       - _StructureState                [PHẦN -> Chương -> Điều tracking]
  -> ragchunking(deduplicate=True)
       - RecursiveCharacterTextSplitter [legal separators]
       - compute_content_hash()         [Level-2 normalized dedup]
       - detect_block_type()            [heading / list / table_like / paragraph]
       - deterministic chunk_id + contiguous chunk_index
  -> build_vector_store()        [writer lock, generation collection, atomic manifest]
```

## 2. Typed Metadata & Provenance (`ingestion_models.py`)

- `SourceFileInfo`: source file identity (`source_sha256`), format, byte size, page count, encryption check, and `extraction_status` (`ok`, `partial_no_text`, `no_selectable_text`).
- `DocumentRevision`: separates `document_id` from `revision_id`, `version_label`, `status`, and `supersedes_revision_id`. Unknown fields remain `None` rather than being fabricated.
- `ExtractionArtifact`: records `parser_name`, `parser_version` (`2.0.0`), `parser_config_hash`, `content_sha256`, and `warnings`.
- `DeduplicationReport`: classifies pairs via `classify_revision_pair()` into `exact_duplicate`, `normalized_duplicate`, or `distinct_revision` without auto-deleting distinct revisions.

## 3. Page Provenance

Each extracted page records four distinct fields instead of relying on a hardcoded offset:
- `pdf_page_index`: 0-based PDF page index.
- `pdf_page_number` / `page`: 1-based PDF page number.
- `printed_page_label`: extracted directly from running handbook footers (`STSV * N` / `N * STSV`) when present.
- `book_page`: parsed integer from `printed_page_label` when numeric (`0` if undetected on PDF; `page_num` on TXT).

# Document Ingestion Operations

## 1. Running Ingestion & Validation

- CLI entrypoint: `utc-ingest` (`python -m student_handbook_rag.ingest [--force] [--data-path ...]`)
- Offline quality & determinism evaluation:
  ```bash
  .venv/bin/python scripts/evaluate_ingestion.py
  ```

## 2. Validation & Safety Guardrails

- **File size limit**: `MAX_INGEST_FILE_BYTES = 50 MiB`
- **PDF page limit**: `MAX_PDF_PAGES = 1000`
- **Signature checks**: PDFs must begin with `%PDF-`; `.txt` files reject `%PDF-` / null bytes and invalid UTF-8.
- **Encrypted / scanned PDFs**: Encrypted PDFs raise `IngestionValidationError`; PDFs with zero selectable text raise `IngestionExtractionError` (no automatic OCR model download). Pages with empty text layers (e.g. cover/back cover) are recorded in `extraction_warnings` with `extraction_status = "partial_no_text"`.
- **Error isolation**: Validation and extraction errors fail before creating or publishing a new Chroma collection; existing published indexes and manifests remain intact.

## 3. Compatibility & Migration Notes

- `INGESTION_VERSION = "2.0.0"`.
- `chunk_id` (`{document}_p{page}_c{idx:04d}`) and contiguous `chunk_index` remain backwards-compatible with `BaselineRetriever` page-continuation expansion and `StudentHandbookRAG` citation validation.
- Existing Chroma indexes remain readable, but re-running `utc-ingest --force` is required to populate the new chunk metadata fields (`part`, `chapter`, `article`, `section_path`, `printed_page_label`, `block_type`, `content_hash`, `ingestion_version`).

# Student Rag

A lightweight, citation-grounded RAG backend for student handbooks and custom PDF/UTF-8 text documents. It combines local Ollama embeddings, embedded Chroma, hybrid dense + lexical RRF retrieval, and Google Gemini JSON generation with claim-level verification.

Python 3.11–3.12 · FastAPI · LangChain · Chroma · Ollama Embeddings · Google Gemini

## Quick Start

Install Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/), then start Ollama and run:

```bash
uv sync --locked --python 3.12
ollama pull qwen3-embedding:0.6b
export GEMINI_API_KEY="your-gemini-api-key"
uv run --locked utc-ingest
uv run --locked utc-doctor
uv run --locked utc-serve
```

On Windows PowerShell, set `$env:GEMINI_API_KEY = "your-gemini-api-key"` and run `.\scripts\start-local.ps1`.

Query from the CLI or open the interactive API docs at `http://127.0.0.1:8000/docs`:

```bash
uv run --locked utc-ask "Quy định điểm F?"
```

## Using Any Handbook or Custom Document

You can index any `.pdf` (with selectable text) or `.txt` (UTF-8) file by pointing `RAG_DATA_PATH` and `RAG_CHROMA_DIR` to your document and target index directory:

```bash
export RAG_DATA_PATH="/path/to/your_handbook.pdf"
export RAG_CHROMA_DIR="./data/chroma/custom"
uv run --locked utc-ingest --force
uv run --locked utc-serve
```

You can also pass `--data-path` and `--persist-dir` directly to `utc-ingest`, then export the same paths before running `utc-doctor`, `utc-ask`, or `utc-serve`.

## Documentation

- [Architecture](docs/architecture.md) (and [ingestion](docs/architecture/document-ingestion.md), [chunking](docs/architecture/hierarchical-chunking.md), [retrieval](docs/architecture/retrieval-ranking.md))
- [Configuration](docs/configuration.md) & [API Contract](docs/api.md)
- [Operations](docs/operations.md) & [Ingestion Operations](docs/operations/ingestion.md)
- [Security](docs/security.md), [Limitations](docs/limitations.md), and [Data Provenance](data/README.md)

## Handbook License & Notice

The bundled sample handbook ([sotaysvk67.pdf](data/raw/sotaysvk67.pdf)) is the **UTC K67 Student Handbook** (Sổ tay sinh viên Trường Đại học Giao thông Vận tải), included with owner permission for reference and educational use only; copyright remains with Trường Đại học Giao thông Vận tải (UTC). See [data/README.md](data/README.md) for provenance details.

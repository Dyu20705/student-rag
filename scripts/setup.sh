#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
uv sync --locked --python 3.12
ollama pull "${RAG_EMBEDDING_MODEL:-qwen3-embedding:0.6b}"
if [ -z "${GEMINI_API_KEY:-}" ] && [ -z "${GOOGLE_API_KEY:-}" ]; then
  echo "Note: Set GEMINI_API_KEY before running utc-doctor, utc-ask, or utc-serve."
fi
uv run --locked utc-ingest
uv run --locked utc-doctor

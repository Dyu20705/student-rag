# Configuration

Settings come from process environment variables. `.env.example` documents them;
the application does not automatically load `.env`. Export values before running
ingestion, doctor, the CLI or the server, and restart after changing them.

| Variable | Default / purpose |
| --- | --- |
| `RAG_PROVIDER` | `gemini` (required for LLM generation) |
| `GEMINI_API_KEY` | Required API key for Google Gemini generation (also accepts `GOOGLE_API_KEY`) |
| `RAG_LLM_MODEL` | `gemini-3.5-flash-lite` |
| `RAG_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `RAG_ALLOW_REMOTE_OLLAMA` | `0`; set `1` explicitly to send embedding text to a remote Ollama endpoint |
| `RAG_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` |
| `RAG_OLLAMA_TIMEOUT` | `120` seconds per I/O operation; range greater than 0 through 600 |
| `RAG_MAX_OUTPUT_TOKENS` | `768`; range 1–4096 |
| `RAG_TEMPERATURE` | `0.0`; range 0–2 |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `600` / `100` characters; size > 0, overlap >= 0 and < size |
| `RAG_CHUNKING_STRATEGY` | `parent_child` (`baseline`, `recursive_paragraph`, `hierarchical`, `parent_child`, `adaptive`) |
| `RAG_RETRIEVAL_K` | `5`; range 1–10 |
| `RAG_FUSION_MODE` | `rrf` (`rrf`, `weighted_rrf`, `slot_legacy`) |
| `RAG_RRF_K` | `60`; >= 1 |
| `RAG_RERANKER_MODE` | `none` (`none`, `heuristic`, `qwen3_http`) |
| `RAG_ADAPTIVE_QUERY_PLANNER` | `1`; set `0` to disable adaptive query planning |
| `RAG_EVIDENCE_CONTEXT_BUILDER` | `1`; set `0` to disable token-budgeted context selection |
| `RAG_CLAIM_VERIFICATION` | `1`; set `0` to disable post-generation claim verification |
| `RAG_DATA_DIR` | Project `data/` directory |
| `RAG_DATA_PATH` | `data/raw/sotaysvk67.pdf` under the configured data directory |
| `RAG_CHROMA_DIR` | `data/chroma/v1_baseline` under the configured data directory |
| `RAG_API_KEY` | Empty; a nonempty value enables bearer authentication for `/ask` |
| `RAG_ALLOWED_ORIGINS` | Empty; comma-separated exact HTTP(S) frontend origins |

Default Ollama URLs must use loopback IPs or `localhost`. Credentials in the URL
are rejected. Remote operation invalidates the local-only privacy claim. Ollama
HTTP clients ignore environment proxies. See [security](security.md).

## Custom source and index

Set both paths in the same shell for every command:

```powershell
$env:RAG_DATA_PATH = 'D:\UTC\handbook.pdf'
$env:RAG_CHROMA_DIR = 'D:\UTC\index'
uv run --locked utc-ingest
uv run --locked utc-doctor
.\scripts\start-local.ps1 -Background
```

Ingestion flags `--data-path` and `--persist-dir` apply to that one command and do
not save settings for later processes. A new shell must export them again. Relative
paths are resolved from the working directory; launch scripts change to the project
root. Installed wheels contain code, not the PDF/benchmark; supply absolute paths
when running outside a source checkout.

Source, embedding or chunk-setting changes require an explicit rebuild followed by
an API restart. Readers reject manifests whose chunk size or overlap differs from
their configuration; `/ready` and `/ask` fail with 503 if an active index becomes
incompatible. Set `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP` consistently for ingestion
and serving. The ingestion flags `--chunk-size` and `--chunk-overlap` affect only
that command, just like the path overrides.

Model/prompt/retrieval changes require fresh benchmark and semantic
review. The context size and reasoning flag are fixed baseline settings in code.

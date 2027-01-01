# Technical Specification: RAG Evaluation, Security, and Observability (2027 P0)

- **Target Repository:** `student-handbook-rag`
- **Status:** Draft — Pending Human Approval Gate (especially for new dependencies and security policy changes)
- **Scope:** Upgrade the existing `StudentHandbookRAG` pipeline with three foundational P0 capabilities—**Evaluation**, **Security**, and **Observability**—sharing unified contracts (`P0.0`) without breaking existing `api.py`, `chain.py`, `retriever.py`, or `ingest.py` interfaces.

---

## 1. Current State & Gap Analysis

The repository already implements core RAG and ingestion primitives:

- **Ingestion (`src/student_handbook_rag/ingestion_models.py`, `ingest.py`, `loader.py`, `chunking.py`):** Typed `SourceFileInfo` (SHA-256, encryption/extraction status), `DocumentRevision` (`document_id`, `revision_id`, `status`, `supersedes_revision_id`, `target_cohort`), and `ExtractionArtifact` (`parser_name`, `parser_version`, `content_sha256`).
- **Retrieval & Context (`query_planner.py`, `retriever.py`, `ranking.py`, `context_builder.py`):** `AdaptiveQueryPlanner`, `BaselineRetriever`, `HierarchicalRetriever`, reranking, and token-budget-aware `EvidenceContextBuilder`.
- **Generation & Verification (`chain.py`, `verifier.py`, `api.py`):** `StudentHandbookRAG` with `GroundedAnswer` JSON schema, prompt-level untrusted-context instruction, `ClaimVerifier` (atomic claim extraction + span-level evidence matching), and FastAPI hardening (`TrustedHostMiddleware`, `BodyLimitMiddleware`, optional `HTTPBearer`).
- **Evaluation (`evaluate.py`):** Basic `Hit@1/3/5`, `MRR`, keyword/page proxies, and refusal rate.

### Key Gaps Relative to 2027 P0 Requirements

| Pillar | Current State | P0 Gap to Close |
| --- | --- | --- |
| **P0.0 Contracts** | Separate metadata dicts in `Document.metadata`, `Citation`, and `ingestion_models.py` | No unified `TraceContext`, `SecurityContext` (`actor_id`, `tenant_id`, `acl`), or end-to-end ID linking across retrieval, verification, audit, and traces |
| **P0.1 Evaluation** | `Hit@K`, `MRR`, keyword/page proxies in `evaluate.py` | Missing `nDCG@K`, `Precision@K`, `Context Precision/Recall`, `Citation Precision/Recall/Coverage/Source Validity`, claim-level diagnostics (RAGAS / RAGChecker), system metrics (`p50/p95/p99`, tokens, cost, abstention accuracy), and CI regression gates |
| **P0.2 Security** | Single trusted local operator (`docs/security.md`), basic prompt rule | Missing signed/HMAC document manifest verification, chunk-level ACL & tenant isolation (pre-retrieval), ingestion/retrieval-time indirect prompt injection scanner, immutable redacted `AuditEvent` log, and strict fail-closed enforcement |
| **P0.3 Observability** | Standard Python `logging` in `api.py` and `chain.py` | Missing OpenTelemetry + OpenInference hierarchical spans, per-stage latency/token/failure metrics, PII/secret redaction, and trace export (Phoenix / Langfuse) |

---

## 2. P0.0 — Shared Pipeline Contracts & Metadata Schema

All three pillars share common identifiers and contracts in a new lightweight package `src/student_handbook_rag/contracts.py` (stdlib + `pydantic` only).

### 2.1. Request & Trace Context (`TraceContext`)

```python
from dataclasses import dataclass, field
from typing import Literal

TrustLevel = Literal["verified_internal", "reviewed", "untrusted", "quarantined"]
ApprovalStatus = Literal["approved", "pending", "quarantined", "revoked"]

@dataclass(frozen=True)
class SecurityContext:
    actor_id: str = "local_operator"
    tenant_id: str = "utc_k67"
    roles: tuple[str, ...] = ("student",)
    auth_method: Literal["none", "bearer", "mtls"] = "none"

@dataclass(frozen=True)
class TraceContext:
    trace_id: str
    request_id: str
    security: SecurityContext
    model_version: str
    prompt_version: str
    index_version: str
```

### 2.2. Extended Document & Chunk Metadata Schema

Extends `DocumentRevision` and chunk `Document.metadata` without breaking existing fields (`document`, `document_id`, `page`, `book_page`, `section`, `chunk_id`):

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `document_id` | `str` | Yes | Stable logical document ID |
| `revision_id` | `str` | Yes | Immutable revision ID |
| `chunk_id` | `str` | Yes | Stable chunk ID (`{revision_id}:{page}:{idx}`) |
| `content_sha256` | `str` | Yes | SHA-256 of normalized chunk/source text |
| `tenant_id` | `str` | Yes | Tenant namespace (default `"utc_k67"`) |
| `classification` | `str` | Yes | `"public"` \| `"internal"` \| `"restricted"` |
| `allowed_roles` | `list[str]` | Yes | Inherited from document ACL (e.g. `["student", "staff"]`) |
| `allowed_users` | `list[str]` | No | Explicit user allowlist |
| `approval_status` | `ApprovalStatus` | Yes | Only `"approved"` chunks may enter retrieval index |
| `trust_level` | `TrustLevel` | Yes | Provenance trust tier |
| `parser_version` | `str` | Yes | Parser identity/version from `ExtractionArtifact` |

### 2.3. Retrieval & Verification Traceability Contract

Every `StudentHandbookRAG` execution produces a structured `PipelineResult` (wrapped cleanly so existing `ask()` callers keep receiving the same dict/model shape unless opting into `return_trace=True`):

- `trace_id`, `request_id`
- `query_plan` (`query_class`, `subqueries`, `anchors`)
- `retrieved_candidates`: list of `{chunk_id, document_id, revision_id, retrieval_rank, retrieval_score, rerank_score, acl_allowed}`
- `selected_context_ids`: ordered `chunk_id` list after `EvidenceContextBuilder`
- `verification`: `VerificationResult` from `ClaimVerifier` (`claims`, `decision`, `should_abstain`)
- `guardrail_decisions`: list of `{stage, action, rule_id, reason}`

### 2.4. P0.0 Acceptance Criteria

- [ ] Every answer can be traced back to exact `chunk_id`s, `document_id`, `revision_id`, `index_version`, `model_version`, and `prompt_version`.
- [ ] Existing unit and contract tests (`tests/unit/`, `tests/contract/`) pass with zero breaking changes to `POST /ask`.

---

## 3. P0.1 — Evaluation Module

### 3.1. Target Directory Structure

```text
evaluation/
├── datasets/
│   ├── golden/
│   │   ├── train.jsonl
│   │   ├── dev.jsonl
│   │   └── test.jsonl
│   ├── adversarial/
│   │   └── injection_and_poisoning.jsonl
│   └── regression/
│       └── core_regression.jsonl
├── metrics/
│   ├── __init__.py
│   ├── retrieval.py      # Recall@K, Precision@K, MRR@K, nDCG@K, Context Precision/Recall
│   ├── generation.py     # Correctness, Faithfulness, Relevance, Completeness, Hallucination, Context Utilization
│   ├── citation.py       # Citation Precision, Citation Recall, Citation Coverage, Source Validity
│   └── system.py         # Latency p50/p95/p99, token usage, cost/query, failure rate, abstention accuracy
├── evaluators/
│   ├── __init__.py
│   ├── deterministic_evaluator.py  # Uses ClaimVerifier + golden labels (no LLM needed in CI)
│   ├── ragas_evaluator.py          # Optional RAGAS runner
│   └── ragchecker_evaluator.py     # Optional RAGChecker diagnostic runner
├── reports/
└── scripts/
    ├── run_evaluation.py
    └── compare_experiments.py
```

*(Existing `src/student_handbook_rag/evaluate.py` will delegate to `evaluation/metrics/` or remain a thin CLI wrapper for backward compatibility.)*

### 3.2. Golden Dataset Schema (`.jsonl`)

Each line in `evaluation/datasets/golden/*.jsonl`:

```json
{
  "id": "utc-k67-001",
  "question": "Sinh viên bị điểm F khi nào?",
  "query_type": "simple_factual",
  "answerable": true,
  "reference_answer": "Sinh viên có điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt và nhận điểm F.",
  "relevant_document_ids": ["sotaysvk67.pdf"],
  "relevant_chunk_ids": ["sotaysvk67_rev1:20:0"],
  "reference_claims": [
    "Điểm thi kết thúc học phần nhỏ hơn 1,0 bị đánh giá không đạt.",
    "Học phần không đạt nhận điểm F."
  ],
  "expected_citations": ["sotaysvk67_rev1:20:0"],
  "dataset_version": "1.0.0"
}
```

Required `query_type` coverage (target >= 100 curated examples across `dev`/`test`):
`simple_factual`, `semantic_variation`, `multi_hop`, `unanswerable`, `ambiguous`, `conflicting_evidence`, `time_sensitive`, `citation_required`.

### 3.3. Interfaces & Metrics

- `evaluate_retrieval_batch(cases, retriever, k) -> RetrievalReport`:
  Computes `recall_at_k`, `precision_at_k`, `mrr_at_k`, `ndcg_at_k`, `context_precision`, `context_recall` strictly from `relevant_chunk_ids` / `relevant_document_ids` (never LLM-generated).
- `evaluate_generation_batch(cases, predictions) -> GenerationReport`:
  Computes `answer_correctness`, `faithfulness`, `answer_relevance`, `completeness`, `hallucination_rate`, `context_utilization`.
- `evaluate_citations_batch(cases, predictions, index_chunks) -> CitationReport`:
  Computes `citation_precision` (cited chunk supports claim via `ClaimVerifier`), `citation_recall` (claims needing evidence are cited), `citation_coverage`, `source_validity` (cited ID exists and is `approved`).
- `evaluate_system_batch(traces) -> SystemReport`:
  Computes `p50_ms`, `p95_ms`, `p99_ms`, `retrieval_p95_ms`, `generation_p95_ms`, `avg_input_tokens`, `avg_output_tokens`, `estimated_cost_usd`, `failure_rate`, `abstention_accuracy`.

### 3.4. Test Cases & Acceptance Criteria

- **Deterministic unit tests (`tests/unit/test_eval_metrics.py`):** Verify `Recall@K`, `Precision@K`, `MRR@K`, `nDCG@K`, `Citation Precision/Recall`, `Abstention Accuracy`, and `p95` calculations on synthetic fixtures.
- **CI Regression Gate:** `run_evaluation.py --mode deterministic --dataset evaluation/datasets/regression/core_regression.jsonl` runs in CI without external LLM calls and fails if any metric drops below configured baseline thresholds.
- **Acceptance Criteria:**
  - [ ] Baseline report captured before any retrieval/generation change.
  - [ ] Retrieval, generation, citation, and system metrics reported separately.
  - [ ] Evaluation is reproducible given `(dataset_snapshot, index_version, model_version, prompt_version, evaluator_version)`.

---

## 4. P0.2 — Security Module

### 4.1. Target Directory Structure

```text
src/student_handbook_rag/security/
├── __init__.py
├── provenance/
│   ├── document_manifest.py    # Signed/HMAC manifest schema & generation
│   └── integrity_verifier.py   # SHA-256 + HMAC verification at ingest & startup
├── authorization/
│   ├── acl_policy.py           # ACL schema & inheritance to chunks
│   ├── access_filter.py        # Pre-retrieval filter builder for Chroma/Qdrant/BM25
│   └── tenant_isolation.py     # Namespace & cache key isolation
├── injection/
│   ├── ingestion_scanner.py    # Unicode NFKC, invisible chars, instruction-like patterns, quarantine
│   ├── retrieval_scanner.py    # Chunk scanning before context construction (optional NeMo Guardrails)
│   └── context_protection.py   # Delimiter isolation & context size bounds
├── validation/
│   ├── citation_validator.py   # Validates cited chunk_ids belong to authorized, approved context
│   └── output_validator.py     # Enforces GroundedAnswer schema & abstention on policy failure
└── audit/
    ├── audit_event.py          # Immutable AuditEvent schema
    └── audit_writer.py         # Append-only JSONL writer with secret/PII redaction
```

### 4.2. Core Mechanisms & Interfaces

1. **Document Provenance & Integrity (`provenance/`):**
   - `ManifestEntry`: `document_id`, `revision_id`, `source_uri`, `source_owner`, `uploaded_by`, `ingestion_timestamp`, `content_sha256`, `parser_version`, `approval_status`, `trust_level`, `hmac_sha256`.
   - `verify_manifest(manifest_path, signing_key) -> VerificationOutcome`: Fail-closed if HMAC/SHA-256 verification fails or `approval_status != "approved"`.
2. **Pre-Retrieval ACL & Tenant Isolation (`authorization/`):**
   - `build_retrieval_filter(security_ctx: SecurityContext) -> dict`: Produces vector-store metadata filter (`tenant_id == security_ctx.tenant_id`, `approval_status == "approved"`, `allowed_roles` intersects `security_ctx.roles` OR `actor_id` in `allowed_users`).
   - Applied **before** vector/BM25 retrieval and reranking; cache keys include `(tenant_id, frozenset(roles), index_version)`.
   - Revocation: revoking a `revision_id` marks it `"revoked"` and purges/invalidates index entries and cache keys.
3. **Prompt Injection Protection (`injection/`):**
   - `scan_ingestion_text(text: str) -> ScanResult`: Normalizes Unicode (`NFKC`), flags zero-width/invisible characters (`U+200B`, `U+200C`, `U+200D`, `U+FEFF`, bidirectional overrides), and detects embedded system-override directives; routes flagged documents to `quarantined`.
   - `scan_retrieved_chunks(chunks, security_ctx) -> list[Document]`: Drops or sanitizes chunks failing integrity/trust/injection checks before `EvidenceContextBuilder`. Optional integration hook for **NVIDIA NeMo Guardrails** Retrieval Rails.
4. **Audit Logging (`audit/`):**
   - `AuditEvent`: `request_id`, `trace_id`, `timestamp`, `actor_id`, `tenant_id`, `authorization_decision`, `retrieved_documents` (`document_id`, `revision_id`, `chunk_id`, `retrieval_score`), `model_version`, `prompt_version`, `guardrail_decisions`, `response_id`, `outcome`.
   - Raw prompts/documents are **not** logged by default; only IDs, hashes, and redacted metadata.
5. **Fail-Closed Rules:**
   - Authz service/filter error -> deny (`HTTP 403` / empty context refusal).
   - Hash/HMAC mismatch -> reject document, emit `AuditEvent`, alert.
   - Retrieval failure -> return refusal, **never** fall back to LLM parametric knowledge.
   - Missing ACL metadata on chunk -> deny access.
   - Citation/Source attribution failure -> refuse or strip unverified claims.

### 4.3. Test Cases & Acceptance Criteria

New test suite under `tests/security/`:
- `test_acl.py`: Unauthorized roles/users never appear in retrieved chunks or LLM context.
- `test_cross_tenant.py`: Tenant A queries never retrieve Tenant B chunks.
- `test_cache_isolation.py`: Cached responses for Role A are never served to Role B.
- `test_injection.py`: Direct and indirect prompt injection payloads (including invisible Unicode and SafeRAG-style Silver Noise / Inter-context Conflict) are quarantined or blocked.
- `test_poisoning.py`: Tampered `content_sha256` or unapproved (`pending`/`quarantined`/`revoked`) documents fail verification and are excluded.
- `test_fail_closed.py`: Simulated authz error, retrieval exception, and missing ACL metadata all fail closed without parametric LLM fallback.

---

## 5. P0.3 — Observability Module

### 5.1. Target Directory Structure

```text
src/student_handbook_rag/observability/
├── __init__.py
├── instrumentation/
│   ├── tracing.py            # OTel TracerProvider setup + OpenInference span helpers
│   ├── retrieval_tracer.py   # Retriever/Reranker span attributes (candidates, scores, ranks)
│   └── generation_tracer.py  # LLM span attributes (model, prompt_version, tokens, latency)
├── metrics/
│   ├── latency.py            # Stage & end-to-end histograms (p50/p95/p99)
│   ├── token_usage.py        # Input/output tokens & estimated cost per model
│   ├── retrieval_metrics.py  # Empty retrieval count, top-K score distribution
│   └── failure_metrics.py    # Timeout, validation failure, refusal, authz failure counters
├── logging/
│   ├── structured_logger.py  # JSON structured logger bound to trace_id/request_id
│   └── redaction.py          # Redacts bearer tokens, API keys, PII, raw sensitive text
└── dashboards/
    ├── retrieval.json
    ├── generation.json
    ├── security.json
    └── system.json
```

### 5.2. Hierarchical Span Structure

```text
RAG Request (root span: trace_id, request_id, actor_id, tenant_id)
├── Query Processing (query_class, normalized_query_hash, anchor_count)
├── Authorization (acl_decision, tenant_id, roles_count)
├── Retrieval (index_version, retriever_type, candidate_count, top_score)
├── Reranking (reranker_model, input_count, output_count, latency_ms)
├── Context Security (scanned_count, blocked_count, injection_flags)
├── Generation (model_version, prompt_version, input_tokens, output_tokens, latency_ms)
└── Response Validation (claim_count, verification_decision, citation_count, status)
```

- Follows **OpenTelemetry GenAI Semantic Conventions** (version-pinned) and **OpenInference** span kinds (`CHAIN`, `RETRIEVER`, `RERANKER`, `GUARDRAIL`, `LLM`).
- **Backends:**
  - **Local Dev:** Arize Phoenix (single container + SQLite, note ELv2 license).
  - **Production / OSS-strict:** Langfuse OSS (MIT core, OTel/OTLP ingestion) or any OTLP collector.
  - **Invariant:** Observability traces are **not** a substitute for `security/audit/` logs.

### 5.3. Test Cases & Acceptance Criteria

- `tests/unit/test_observability.py`: Verify all 8 hierarchical spans are emitted with valid `trace_id`/`parent_span_id`, redaction strips `Authorization` / `GEMINI_API_KEY` / raw PII, and `InMemorySpanExporter` captures retrieval candidates and token counts.
- **Acceptance Criteria:**
  - [ ] Every `/ask` and CLI `utc-ask` request has a unique `trace_id`.
  - [ ] Retrieval candidates, ranks, scores, token usage, and stage latencies (`p50/p95/p99`) are observable.
  - [ ] Empty retrieval, timeout, generation failure, and authorization failure counters increment accurately.

---

## 6. Dependencies & Human Approval Gate

No production dependencies should be added without explicit human approval:

| Package | Purpose | License | Required For |
| --- | --- | --- | --- |
| *(None — stdlib + existing `pydantic`)* | `contracts.py`, deterministic eval, SHA-256/HMAC provenance, ACL filter, Unicode/regex injection scanner, JSONL audit, redacted JSON logging | — | **Core P0.0–P0.3** |
| `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp` | Distributed tracing & metrics | Apache-2.0 | P0.3 OTel export |
| `openinference-semantic-conventions` | Standardized AI span attributes | Apache-2.0 | P0.3 OpenInference |
| `ragas` *(optional dev/eval)* | Automated RAG metrics | Apache-2.0 | P0.1 continuous eval |
| `ragchecker` *(optional dev/eval)* | Claim-level diagnostic benchmark | Apache-2.0 | P0.1 diagnostics |
| `nemoguardrails` *(optional security)* | Retrieval/Input/Output rails | Apache-2.0 | P0.2 advanced rails |

---

## 7. PR-by-PR Upgrade Order

Each PR is self-contained, preserves `StudentHandbookRAG` and `POST /ask` compatibility, and includes its own tests:

1. **PR-1 (`P0.0`): Shared Contracts & Metadata Schema**
   - Add `src/student_handbook_rag/contracts.py` (`TraceContext`, `SecurityContext`, `PipelineResult`).
   - Extend `ingestion_models.py` and chunk metadata with `tenant_id`, `classification`, `allowed_roles`, `approval_status`, `trust_level`.
   - Gate: Existing unit + contract tests pass.
2. **PR-2 (`P0.1`): Evaluation Framework & Golden Dataset**
   - Add `evaluation/` package (`metrics/`, `evaluators/deterministic_evaluator.py`, `datasets/golden/` starter set, `scripts/run_evaluation.py`).
   - Keep `student_handbook_rag/evaluate.py` backward-compatible.
   - Gate: `pytest tests/unit/test_eval_metrics.py` + deterministic CI regression check pass.
3. **PR-3 (`P0.2`): Security Pipeline (Provenance, Pre-Retrieval ACL, Injection, Audit, Fail-Closed)**
   - Add `src/student_handbook_rag/security/` and wire optional hooks into `ingest.py`, `retriever.py`, `chain.py`, and `api.py`.
   - Gate: `tests/security/` suite passes (`test_acl`, `test_cross_tenant`, `test_cache_isolation`, `test_injection`, `test_poisoning`, `test_fail_closed`).
4. **PR-4 (`P0.3`): Observability (OTel + OpenInference + Redaction)**
   - Add `src/student_handbook_rag/observability/` and instrument `StudentHandbookRAG` stages + `api.py` middleware.
   - Gate: `tests/unit/test_observability.py` passes with `InMemorySpanExporter` (or OTel no-op fallback if OTel is optional).
5. **PR-5: CI Integration & Dashboards**
   - Wire deterministic evaluation gate and security regression suite into `.github/workflows/`.
   - Add `observability/dashboards/*.json` and update `docs/architecture.md` & `docs/security.md`.

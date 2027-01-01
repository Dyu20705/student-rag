"""Versioned Chroma indexes with atomic publication and a single writer lock."""

import hashlib
import json
import logging
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from student_handbook_rag import config
from student_handbook_rag.chunking import chunk_documents
from student_handbook_rag.config import (
    CHROMA_DEFAULT_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKING_STRATEGY,
    EMBEDDING_MODEL,
    RAW_DATA_PATH,
)
from student_handbook_rag.loader import ragchunking, ragload, resolve_data_path
from student_handbook_rag.security.injection.retrieval_scanner import scan_ingestion_text

logger = logging.getLogger(__name__)


class IndexNotReadyError(RuntimeError):
    """Signals that no complete, compatible index is available."""


def _extract_retry_delay_seconds(message: str, default: float = 65.0) -> float:
    """Parses provider retry delay seconds from an error message when present."""
    match = re.search(
        r"(?:retry in\s+|retryDelay['\":\s]+)(\d+(?:\.\d+)?)s", message, re.IGNORECASE
    )
    if match:
        return max(float(match.group(1)) + 2.0, 5.0)
    return default


def _add_documents_with_retry(db, batch, ids: list[str], *, max_retries: int = 5) -> None:
    """Adds a document batch to Chroma, retrying transient 429 rate-limit errors."""
    for attempt in range(max_retries + 1):
        try:
            db.add_documents(batch, ids=ids)
            return
        except Exception as exc:
            message = str(exc)
            is_rate_limit = "429" in message or "RESOURCE_EXHAUSTED" in message
            if not is_rate_limit or attempt == max_retries:
                raise
            delay = _extract_retry_delay_seconds(message)
            logger.warning(
                "Embedding rate limit hit (attempt %d/%d); waiting %.1fs before retry",
                attempt + 1,
                max_retries,
                delay,
            )
            time.sleep(delay)


def get_embedding_function(model: str | None = None) -> OllamaEmbeddings:
    """Initializes the local Ollama embedding model (default: qwen3-embedding:0.6b)."""
    config.validate_config()
    resolved_model = config.EMBEDDING_MODEL if model is None else model
    return OllamaEmbeddings(
        model=resolved_model,
        base_url=config.OLLAMA_BASE_URL,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT, "trust_env": False},
    )


def _manifest_path(persist_dir, collection_name):
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,63}", collection_name):
        raise ValueError("Invalid collection name")
    return Path(persist_dir).resolve() / f"{collection_name}.manifest.json"


def _parents_path(persist_dir, collection_name):
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,63}", collection_name):
        raise ValueError("Invalid collection name")
    return Path(persist_dir).resolve() / f"{collection_name}.parents.json"


def load_parent_documents(
    persist_dir=CHROMA_DEFAULT_DIR,
    collection_name="utc_handbook",
) -> list[Document]:
    """Loads persisted parent documents for hierarchical retrieval when present."""
    path = _parents_path(persist_dir, collection_name)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"]) for item in payload
    ]


def read_manifest(
    persist_dir=CHROMA_DEFAULT_DIR,
    collection_name="utc_handbook",
    *,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    chunk_strategy=CHUNKING_STRATEGY,
):
    """Reads and validates the active index manifest against current configuration."""
    path = _manifest_path(persist_dir, collection_name)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest_strategy = manifest.get("chunk_strategy", "baseline")
        if (
            manifest["schema_version"] != 1
            or manifest["chunk_count"] <= 0
            or manifest["embedding_model"] != EMBEDDING_MODEL
            or manifest["chunk_size"] != chunk_size
            or manifest["chunk_overlap"] != chunk_overlap
            or manifest_strategy != chunk_strategy
            or not re.fullmatch(
                re.escape(collection_name) + r"_[0-9a-f]{32}", manifest["collection"]
            )
        ):
            raise ValueError("Incompatible manifest")
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IndexNotReadyError("Index missing or incompatible; run utc-ingest --force") from exc


def _open_index(
    persist_dir,
    collection_name,
    embedding,
    chunk_size,
    chunk_overlap,
    chunk_strategy=CHUNKING_STRATEGY,
):
    manifest = read_manifest(
        persist_dir,
        collection_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_strategy=chunk_strategy,
    )
    db = Chroma(
        persist_directory=str(Path(persist_dir).resolve()),
        embedding_function=embedding,
        collection_name=manifest["collection"],
        create_collection_if_not_exists=False,
    )
    if db._collection.count() != manifest["chunk_count"]:
        raise IndexNotReadyError("Index count differs from manifest; rebuild required")
    return db


def validate_source(manifest, data_path=RAW_DATA_PATH):
    """Ensures displayed page references still match the indexed source bytes."""
    try:
        digest = hashlib.sha256(Path(resolve_data_path(data_path)).read_bytes()).hexdigest()
        if digest != manifest["source_sha256"]:
            raise ValueError("Source changed")
    except (OSError, KeyError, ValueError) as exc:
        raise IndexNotReadyError("Source differs from indexed snapshot; rebuild required") from exc


def _write_json_atomic(
    target: Path, temp: Path, payload: object, *, indent: int | None = None
) -> None:
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)


def _prepare_chunks(
    source: Path, chunk_strategy: str, chunk_size: int, chunk_overlap: int
) -> tuple[list[Document], list[Document], int]:
    loaded_docs = ragload(str(source))
    parent_chunks: list[Document] = []
    if chunk_strategy == "baseline":
        chunks = ragchunking(loaded_docs, chunk_size, chunk_overlap)
    else:
        chunk_res = chunk_documents(
            loaded_docs,
            strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks = chunk_res.child_chunks
        parent_chunks = chunk_res.parent_chunks
    if not chunks:
        raise ValueError("Source contains no extractable text")

    flagged_injection_chunks = 0
    for chunk in chunks:
        if scan_ingestion_text(chunk.page_content).is_suspicious:
            flagged_injection_chunks += 1
            chunk.metadata["ingestion_flagged"] = True
    if flagged_injection_chunks:
        logger.warning("ingestion_injection_flagged count=%d", flagged_injection_chunks)
    return chunks, parent_chunks, flagged_injection_chunks


def build_vector_store(
    persist_dir=CHROMA_DEFAULT_DIR,
    data_path=RAW_DATA_PATH,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    force_rebuild=False,
    collection_name="utc_handbook",
    load_only=False,
    chunk_strategy=CHUNKING_STRATEGY,
):
    """Publishes an immutable generation after every batch succeeds; preserves the old one.

    Readers never ingest. Failed generations are deleted, previous generations stay
    available for rollback. Existing unversioned indexes require explicit --force.
    """
    embedding = get_embedding_function()
    path = _manifest_path(persist_dir, collection_name)
    if load_only:
        validate_source(
            read_manifest(
                persist_dir,
                collection_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunk_strategy=chunk_strategy,
            ),
            data_path,
        )
        return _open_index(
            persist_dir,
            collection_name,
            embedding,
            chunk_size,
            chunk_overlap,
            chunk_strategy=chunk_strategy,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.parent / "ingest.lock"), timeout=0):
        if path.exists() and not force_rebuild:
            manifest = read_manifest(
                persist_dir,
                collection_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunk_strategy=chunk_strategy,
            )
            source = Path(resolve_data_path(data_path))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if (
                digest != manifest["source_sha256"]
                or chunk_size != manifest["chunk_size"]
                or chunk_overlap != manifest["chunk_overlap"]
            ):
                raise IndexNotReadyError("Source or chunk settings changed; run utc-ingest --force")
            return _open_index(
                persist_dir,
                collection_name,
                embedding,
                chunk_size,
                chunk_overlap,
                chunk_strategy=chunk_strategy,
            )
        if (path.parent / "chroma.sqlite3").exists() and not path.exists() and not force_rebuild:
            raise IndexNotReadyError("Unversioned index found; run utc-ingest --force")
        source = Path(resolve_data_path(data_path))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        chunks, parent_chunks, flagged_injection_chunks = _prepare_chunks(
            source, chunk_strategy, chunk_size, chunk_overlap
        )
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("Source changed during extraction; retry ingestion")
        generation = f"{collection_name}_{uuid.uuid4().hex}"
        db = Chroma(
            persist_directory=str(path.parent),
            embedding_function=embedding,
            collection_name=generation,
            collection_metadata={"hnsw:space": "cosine"},
        )
        temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        parents_file = _parents_path(persist_dir, collection_name)
        parents_temp = parents_file.with_name(f"{parents_file.name}.{uuid.uuid4().hex}.tmp")
        try:
            for i in range(0, len(chunks), 50):
                batch = chunks[i : i + 50]
                _add_documents_with_retry(db, batch, ids=[c.metadata["chunk_id"] for c in batch])
            if db._collection.count() != len(chunks):
                raise IndexNotReadyError("Incomplete index; previous generation preserved")
            manifest = {
                "schema_version": 1,
                "collection": generation,
                "embedding_model": EMBEDDING_MODEL,
                "source_sha256": digest,
                "source_document": source.name,
                "chunk_count": len(chunks),
                "parent_count": len(parent_chunks),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "chunk_strategy": chunk_strategy,
                "distance_metric": "cosine",
                "flagged_injection_chunks": flagged_injection_chunks,
                "created_at": datetime.now(UTC).isoformat(),
            }
            validate_source(manifest, str(source))
            if parent_chunks:
                parent_payload = [
                    {"page_content": p.page_content, "metadata": p.metadata} for p in parent_chunks
                ]
                _write_json_atomic(parents_file, parents_temp, parent_payload)
            else:
                parents_file.unlink(missing_ok=True)
            _write_json_atomic(path, temp, manifest, indent=2)
        except BaseException:
            db.delete_collection()
            raise
        finally:
            temp.unlink(missing_ok=True)
            parents_temp.unlink(missing_ok=True)
        return db


def similarity_search_with_scores(vector_db, query, k=3):
    """Returns top-k documents with similarity scores from the vector store."""
    return vector_db.similarity_search_with_score(query, k=k)

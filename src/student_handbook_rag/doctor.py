"""Read-only local dependency checks; exits nonzero when not ready."""

import json
import sys

import httpx

from student_handbook_rag import config
from student_handbook_rag.config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    validate_config,
    validate_llm_config,
)
from student_handbook_rag.vectorstore import build_vector_store, read_manifest


def check_models():
    """Verifies local Ollama embedding and Gemini LLM endpoint availability."""
    validate_llm_config()
    with httpx.Client(timeout=3, trust_env=False) as client:
        response = client.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
        response.raise_for_status()
        names = {model["name"] for model in response.json()["models"]}
    if EMBEDDING_MODEL not in names and f"{EMBEDDING_MODEL}:latest" not in names:
        raise RuntimeError(f"Missing Ollama embedding model: {EMBEDDING_MODEL}")

    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": config.GEMINI_API_KEY},
        )
        response.raise_for_status()


def main():
    """Runs readiness checks for configuration, models, and the active index."""
    try:
        validate_config()
        check_models()
        db = build_vector_store(load_only=True)
        manifest = read_manifest()
        # Exercise embedding and vector dimension compatibility, without generation.
        if not db.similarity_search("quy chế đào tạo", k=1):
            raise RuntimeError("Retrieval returned no documents")
        print(
            json.dumps(
                {
                    "status": "ready",
                    "chunks": manifest["chunk_count"],
                    "source_sha256": manifest["source_sha256"],
                    "embedding_model": EMBEDDING_MODEL,
                    "llm_model": LLM_MODEL,
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:
        action = (
            "Check GEMINI_API_KEY, Ollama (qwen3-embedding:0.6b), and network access, "
            "then run utc-ingest --force"
        )
        print(
            json.dumps(
                {
                    "status": "not_ready",
                    "error_type": type(exc).__name__,
                    "action": action,
                }
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())

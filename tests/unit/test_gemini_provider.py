import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings

from student_handbook_rag import config, vectorstore
from student_handbook_rag.chain import GroundedAnswer, create_llm
from student_handbook_rag.vectorstore import get_embedding_function


def test_invalid_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "PROVIDER", "ollama")
    with pytest.raises(ValueError, match="RAG_PROVIDER"):
        config.validate_config()


def test_gemini_llm_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        config.validate_llm_config()


def test_create_llm_always_uses_gemini(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLM_MODEL", "gemini-2.5-flash")

    llm = create_llm()

    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == "gemini-2.5-flash"
    assert llm.temperature == 0
    assert llm.max_output_tokens == config.MAX_OUTPUT_TOKENS
    assert llm.response_mime_type == "application/json"
    assert llm.response_schema == GroundedAnswer.model_json_schema()


def test_get_embedding_function_uses_ollama_qwen3_embedding(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "qwen3-embedding:0.6b")

    embedding = get_embedding_function()

    assert isinstance(embedding, OllamaEmbeddings)
    assert embedding.model == "qwen3-embedding:0.6b"


def test_add_documents_with_retry_retries_on_429(monkeypatch):
    sleeps = []
    monkeypatch.setattr(vectorstore.time, "sleep", lambda seconds: sleeps.append(seconds))

    class FakeDB:
        def __init__(self):
            self.calls = 0

        def add_documents(self, batch, ids):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 23.2s.")

    db = FakeDB()
    vectorstore._add_documents_with_retry(db, ["doc1"], ids=["1"])

    assert db.calls == 2
    assert sleeps == [pytest.approx(25.2)]


def test_add_documents_with_retry_does_not_retry_other_errors(monkeypatch):
    sleeps = []
    monkeypatch.setattr(vectorstore.time, "sleep", lambda seconds: sleeps.append(seconds))

    class FakeDB:
        def add_documents(self, batch, ids):
            raise RuntimeError("403 PERMISSION_DENIED")

    with pytest.raises(RuntimeError, match="403 PERMISSION_DENIED"):
        vectorstore._add_documents_with_retry(FakeDB(), ["doc1"], ids=["1"])

    assert sleeps == []

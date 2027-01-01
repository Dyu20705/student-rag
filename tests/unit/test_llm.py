from langchain_google_genai import ChatGoogleGenerativeAI

from student_handbook_rag import config
from student_handbook_rag.chain import GroundedAnswer, create_llm
from student_handbook_rag.config import LLM_MODEL, MAX_OUTPUT_TOKENS


def test_generation_settings_preserve_qualified_baseline(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    llm = create_llm()
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == LLM_MODEL
    assert llm.temperature == 0
    assert llm.max_output_tokens == MAX_OUTPUT_TOKENS
    assert llm.response_mime_type == "application/json"
    assert llm.response_schema == GroundedAnswer.model_json_schema()

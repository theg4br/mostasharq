"""Phase 1 tests: configuration defaults, schemas, and /health endpoint."""

from fastapi.testclient import TestClient

from app.core.config import (
    EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
    LEGAL_IRAC_SYSTEM_PROMPT,
    Settings,
)
from app.core.schemas import ChatRequest, ResponseMode
from app.main import create_app


def test_settings_defaults_match_3b_cpu_spec() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_model_name == "Qwen2.5-3B-Instruct.Q4_K_M.gguf"
    assert settings.llm_max_tokens == 768
    assert settings.llm_temperature == 0.25
    assert settings.llm_top_p == 0.9
    assert settings.llm_min_p == 0.05
    assert settings.llm_repeat_penalty == 1.12
    assert settings.llm_repeat_last_n == 128
    assert settings.embedding_model == "intfloat/multilingual-e5-small"
    assert settings.embedding_dim == 384
    assert settings.qdrant_public_collection == "egyptian_law_public"
    assert settings.qdrant_private_collection == "company_private_cases"
    assert settings.rag_public_top_k == 3
    assert settings.rag_private_top_k == 2
    assert settings.rag_score_threshold == 0.65


def test_system_prompts_preserve_exact_trained_wording() -> None:
    assert "التكييف القانوني للواقعة" in LEGAL_IRAC_SYSTEM_PROMPT
    assert "التحليل التفصيلي" in LEGAL_IRAC_SYSTEM_PROMPT
    assert "النتيجة القانونية والخطوات العملية أو سبل الطعن" in LEGAL_IRAC_SYSTEM_PROMPT
    assert "بالعامية المصرية البسيطة" in EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    assert "موقفك القانوني إيه بالظبط" in EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT


def test_chat_request_privacy_default_for_company_id() -> None:
    public_req = ChatRequest(query="ما هي مدة التقادم في القانون المدني؟")
    assert public_req.allow_web_search is True
    assert public_req.mode == ResponseMode.AUTO

    private_req = ChatRequest(
        query="هل بند الشرط الجزائي في العقد صحيح؟",
        company_id="acme-eg",
    )
    assert private_req.allow_web_search is False

    explicit_override = ChatRequest(
        query="هل بند الشرط الجزائي في العقد صحيح؟",
        company_id="acme-eg",
        allow_web_search=True,
    )
    assert explicit_override.allow_web_search is True


def test_health_endpoint_ok_with_injected_mode() -> None:
    app = create_app(
        settings=Settings(_env_file=None, enable_redis_cache=False),
        check_health_dependencies=False,
    )
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app"] == "MostasharQ"
    assert body["dependencies"]["qdrant"]["status"] == "ok"
    assert body["dependencies"]["llama_server"]["status"] == "ok"
    assert body["dependencies"]["redis"]["status"] == "disabled"

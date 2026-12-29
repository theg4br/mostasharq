"""Unit and integration tests for the deterministic legal harness around the 3B LLM."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.schemas import Citation, SourceType
from app.main import create_app
from app.services.cache import CacheService
from app.services.harness import (
    audit_grounding,
    contextualize_query,
    deduplicate_citations,
    expand_legal_query,
    format_grounded_evidence,
    merge_and_rank_citations,
    score_web_domain,
)
from app.services.llm_client import LLMClientService
from app.services.vector_store import VectorStoreService
from tests.conftest import FakeEmbeddingService
from tests.test_phase3_chat_pipeline import (
    FakeLLMClient,
    FakeWebSearch,
    InMemoryAsyncRedis,
    parse_sse_events,
)


def test_contextualize_query_enriches_followups_only() -> None:
    history = [
        {"role": "user", "content": "ما هي عقوبة جريمة السرقة في قانون العقوبات المصري؟"},
        {"role": "assistant", "content": "تعاقب المادة 318 بالحبس مدة لا تتجاوز سنتين."},
    ]
    followup = contextualize_query("طب لو حصلت بالليل ومعاه سلاح؟", history=history)
    assert "عقوبة جريمة السرقة" in followup
    assert "طب لو حصلت بالليل ومعاه سلاح؟" in followup

    standalone = contextualize_query(
        "ما هي شروط رفع دعوى صحة التوقيع في القانون المدني المصري وإجراءاتها بالتفصيل؟",
        history=history,
    )
    assert "السرقة" not in standalone


def test_expand_legal_query_maps_egyptian_colloquial_to_statute_terms() -> None:
    expanded = expand_legal_query("فصلوني من الشغل بدون سبب")
    assert "الفصل التعسفي" in expanded
    assert "قانون العمل" in expanded

    cyber = expand_legal_query("حولت فلوس على انستاباي وعمل لي بلوك")
    assert "قانون 175 لسنة 2018" in cyber


def test_exact_article_lookup_prioritizes_cited_article_in_vector_store(
    memory_vector_store: VectorStoreService,
) -> None:
    memory_vector_store.upsert_public_records(
        [
            {
                "source_type": "statute",
                "law_name": "قانون العمل المصري",
                "law_number": "12 لسنة 2003",
                "article_number": "122",
                "text": "مادة 122: إذا أنهى أحد الطرفين العقد دون مبرر مشروع كافٍ التزم بتعويض الطرف الآخر.",
            },
            {
                "source_type": "statute",
                "law_name": "قانون العقوبات المصري",
                "law_number": "58 لسنة 1937",
                "article_number": "318",
                "text": "مادة 318: يعاقب بالحبس مدة لا تتجاوز سنتين على السرقات البسيطة.",
            },
        ]
    )

    results = memory_vector_store.search_public("مادة 122", top_k=2)
    assert results
    assert results[0].metadata.get("article_number") == "122"
    assert results[0].score >= 0.84


def test_deduplication_and_authority_ranking_preserve_high_confidence_statutes() -> None:
    statute = Citation(
        source_type=SourceType.STATUTE,
        title="قانون العمل المصري - مادة 122",
        text="مادة 122: تعويض الفصل التعسفي لا يقل عن أجر شهرين عن كل سنة خدمة.",
        score=0.86,
        metadata={"law_name": "قانون العمل المصري", "article_number": "122"},
    )
    near_dup = Citation(
        source_type=SourceType.STATUTE,
        title="قانون العمل المصري - مادة 122",
        text="مادة 122: تعويض الفصل التعسفي لا يقل عن أجر شهرين عن كل سنة خدمة",
        score=0.82,
        metadata={"law_name": "قانون العمل المصري", "article_number": "122"},
    )
    blog_web = Citation(
        source_type=SourceType.WEB_SEARCH,
        title="مدونة عامة",
        text="شرح عام حول حقوق العمال في مصر.",
        score=0.5,
        metadata={"source_url": "https://random-blog.example/post"},
    )
    official_web = Citation(
        source_type=SourceType.WEB_SEARCH,
        title="منشورات قانونية - قانون العمل",
        text="نص رسمي لشرح تعويض الفصل التعسفي.",
        score=0.5,
        metadata={"source_url": "https://manshurat.org/node/14681"},
    )

    assert score_web_domain("https://manshurat.org/node/14681") > score_web_domain(
        "https://random-blog.example/post"
    )
    assert len(deduplicate_citations([statute, near_dup])) == 1

    merged = merge_and_rank_citations(
        qdrant_citations=[statute, near_dup],
        web_citations=[blog_web, official_web],
        best_qdrant_score=0.86,
        high_confidence_threshold=0.78,
    )
    assert merged[0].source_type == SourceType.STATUTE
    assert merged[1].metadata["source_url"] == "https://manshurat.org/node/14681"


def test_format_grounded_evidence_includes_verified_fact_header_and_authority_labels() -> None:
    citations = [
        Citation(
            source_type=SourceType.STATUTE,
            title="قانون العمل المصري - مادة 122",
            text="تعويض الفصل التعسفي لا يقل عن أجر شهرين عن كل سنة خدمة.",
            score=0.9,
            metadata={"law_name": "قانون العمل المصري", "article_number": "122"},
        ),
        Citation(
            source_type=SourceType.PUBLIC_CASE,
            title="محكمة النقض - طعن رقم 4521 - لسنة 88",
            text="استقر قضاء النقض على وجوب تسبيب الفصل التأديبي.",
            score=0.82,
            metadata={"court_name": "محكمة النقض", "case_number": "4521", "year": "88"},
        ),
    ]
    formatted = format_grounded_evidence(citations)
    assert "ملخص المراجع الموثقة" in formatted
    assert "مادة 122 (قانون العمل المصري)" in formatted
    assert "طعن 4521 لسنة 88" in formatted
    assert "نص قانوني رسمي" in formatted
    assert "حكم قضائي رسمي" in formatted


def test_zero_evidence_abstains_without_calling_llm(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    settings = Settings(
        _env_file=None,
        enable_redis_cache=False,
        strict_grounding_abstention=True,
    )
    fake_llm = FakeLLMClient(settings)
    empty_web = FakeWebSearch(results=[])
    empty_web._results = []

    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=empty_web,
        llm_client=fake_llm,
        check_health_dependencies=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={"query": "ما هو حكم قانون افتراضي غير موجود تماماً في القاعدة؟"},
        )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[-1] == ("done", {"finish_reason": "no_evidence"})
    assert len(fake_llm.calls) == 0


def test_post_generation_audit_flags_hallucinated_article_and_skips_cache(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    memory_vector_store.upsert_public_records(
        [
            {
                "source_type": "statute",
                "law_name": "قانون العمل المصري",
                "law_number": "12 لسنة 2003",
                "article_number": "122",
                "text": "مادة 122: تعويض الفصل التعسفي لا يقل عن أجر شهرين عن كل سنة خدمة.",
            }
        ]
    )

    settings = Settings(_env_file=None, enable_redis_cache=True, rag_score_threshold=0.2)
    hallucinating_llm = FakeLLMClient(
        settings,
        tokens=["طبقاً للمادة 122 والمادة 999 من قانون العمل يستحق العامل تعويضاً."],
    )
    redis_double = InMemoryAsyncRedis()
    cache = CacheService(enabled=True, client=redis_double)

    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=FakeWebSearch(),
        llm_client=hallucinating_llm,
        cache_service=cache,
        check_health_dependencies=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={"query": "ما هو تعويض الفصل التعسفي وفق المادة 122 من قانون العمل؟"},
        )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)

    ver_events = [data for name, data in events if name == "verification"]
    assert len(ver_events) == 1
    assert ver_events[0]["grounded"] is False
    assert "122" in ver_events[0]["verified_articles"]
    assert "999" in ver_events[0]["unverified_articles"]

    full_text = "".join(data["delta"] for name, data in events if name == "token")
    assert "تنبيه تدقيق آلي" in full_text
    assert "مادة 999" in full_text
    # Ungrounded answers must never poison Redis cache
    assert len(redis_double.store) == 0


def test_audit_grounding_passes_when_all_cited_articles_are_verified() -> None:
    cit = Citation(
        source_type=SourceType.STATUTE,
        title="قانون العمل - مادة 122",
        text="مادة 122: تعويض الفصل التعسفي.",
        score=0.95,
        metadata={"article_number": "122"},
    )
    audit = audit_grounding("وفقاً للمادة 122 يستحق العامل التعويض.", [cit])
    assert audit.grounded is True
    assert audit.verified_articles == ["122"]
    assert audit.unverified_articles == []
    assert audit.warning_note is None


def test_llm_client_supports_formal_temperature_override() -> None:
    settings = Settings(_env_file=None)
    client = LLMClientService(settings=settings)
    formal_payload = client.build_payload("sys", "usr", temperature=settings.llm_formal_temperature)
    assert formal_payload["temperature"] == 0.15


def test_hybrid_rerank_ranks_actual_theft_article_above_unrelated_murder_article() -> None:
    from app.services.vector_store import _hybrid_rerank

    unrelated_thuggery = Citation(
        source_type=SourceType.STATUTE,
        title="قانون العقوبات المصري - مادة 375 مكرر",
        text="تكون العقوبة الإعدام إذا اقترنت بجناية القتل العمد.",
        score=0.88,
        metadata={"article_number": "375 مكرر"},
    )
    actual_theft = Citation(
        source_type=SourceType.STATUTE,
        title="قانون العقوبات المصري - مادة 314",
        text="يعاقب بالسجن المشدد من ارتكب سرقة بإكراه.",
        score=0.86,
        metadata={"article_number": "314"},
    )

    ranked = _hybrid_rerank(
        expand_legal_query("عايز اعرف عقوبه السرقه العمد في القانون المصري"),
        [unrelated_thuggery, actual_theft],
        top_k=2,
    )
    assert ranked[0].metadata["article_number"] == "314"

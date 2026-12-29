"""Phase 3 tests: router guardrail, web fallback privacy, Redis cache, LLM client, and SSE chat."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.schemas import Citation, ResponseMode, SourceType
from app.main import create_app
from app.services.cache import CacheService
from app.services.llm_client import LLMClientService
from app.services.router import QueryRouterService
from app.services.vector_store import VectorStoreService
from app.services.web_search import WebSearchService
from tests.conftest import FakeEmbeddingService


class FakeLLMClient(LLMClientService):
    """Records calls and yields deterministic streamed tokens."""

    def __init__(self, settings: Settings, tokens: Optional[List[str]] = None) -> None:
        super().__init__(settings=settings)
        self.tokens = tokens or ["### 1) التكييف القانوني\n", "ينطبق نص المادة 122 من قانون العمل."]
        self.calls: List[Dict[str, Any]] = []

    async def stream_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[str]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "history": history,
            }
        )
        for token in self.tokens:
            yield token


class FakeWebSearch(WebSearchService):
    """Deterministic web search double tracking invocations."""

    def __init__(self, results: Optional[List[Citation]] = None) -> None:
        super().__init__(max_results=3)
        self.calls: List[str] = []
        self._results = results or [
            Citation(
                source_type=SourceType.WEB_SEARCH,
                title="قانون العمل المصري - نتيجة بحث",
                text="تحدد المادة 122 تعويض الفصل التعسفي بما لا يقل عن أجر شهرين عن كل سنة.",
                score=0.5,
                metadata={"source_url": "https://example.org/labor-122"},
            )
        ]

    async def search(self, query: str, max_results: int | None = None) -> List[Citation]:
        self.calls.append(query)
        return list(self._results)


class InMemoryAsyncRedis:
    """Minimal async Redis double for cache hit/miss testing."""

    def __init__(self) -> None:
        self.store: Dict[str, str] = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Optional[str]:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int = 3600) -> bool:
        self.store[key] = value
        return True

    async def aclose(self) -> None:
        return None


def parse_sse_events(raw_body: str) -> List[Tuple[str, Dict[str, Any]]]:
    events: List[Tuple[str, Dict[str, Any]]] = []
    current_event = "message"
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = current_event
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_line = line[len("data:") :].strip()
        if data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def test_router_blocks_non_legal_queries_and_detects_dialects() -> None:
    router = QueryRouterService()

    non_legal = router.route("قولي طريقة عمل الملوخية بالجمبري")
    assert non_legal.in_scope is False
    assert non_legal.refusal_message is not None

    colloquial = router.route("فصلوني من الشغل بدون سبب، أعمل إيه بالظبط عشان آخد حقي؟")
    assert colloquial.in_scope is True
    assert colloquial.mode == "egyptian_colloquial"

    instapay_fraud = router.route(
        "حولت فلوس لحد على انستاباي عشان أشتري حاجة أونلاين وعمل لي بلوك، إزاي أتصرف؟"
    )
    assert instapay_fraud.in_scope is True
    assert instapay_fraud.mode == "egyptian_colloquial"

    formal = router.route("ما هو التكييف القانوني للفصل التعسفي طبقاً للمادة 122 من قانون العمل؟")
    assert formal.in_scope is True
    assert formal.mode == "legal_irac"

    forced = router.route(
        "فصلوني من الشغل، أعمل إيه؟",
        requested_mode=ResponseMode.LEGAL_IRAC,
    )
    assert forced.mode == "legal_irac"

    identity = router.route("انت مين وبتعمل ايه")
    assert identity.in_scope is True
    assert identity.direct_reply is not None
    assert "مستشارَك" in identity.direct_reply


def test_llm_client_payload_uses_cpu_tuned_defaults() -> None:
    settings = Settings(_env_file=None)
    client = LLMClientService(settings=settings)
    payload = client.build_payload("sys", "usr")
    assert payload["model"] == "Gemma3-4B-It.Q4_K_M.gguf"
    assert payload["messages"] == [{"role": "user", "content": "sys\n\nusr"}]
    assert payload["max_tokens"] == 1024
    assert payload["temperature"] == 0.25
    assert payload["top_p"] == 0.9
    assert payload["min_p"] == 0.05
    assert payload["repeat_penalty"] == 1.18
    assert payload["repeat_last_n"] == 128
    assert payload["stream"] is True
    assert payload["cache_prompt"] is True


def test_out_of_scope_query_skips_llm_and_web_search(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    settings = Settings(_env_file=None, enable_redis_cache=False)
    fake_llm = FakeLLMClient(settings)
    fake_web = FakeWebSearch()
    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=fake_web,
        llm_client=fake_llm,
        check_health_dependencies=False,
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/chat", json={"query": "احكيلي نكتة مضحكة دلوقتي"})
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    event_names = [e[0] for e in events]
    assert event_names == ["metadata", "citations", "token", "done"]
    assert events[0][1]["in_scope"] is False
    assert events[-1][1]["finish_reason"] == "out_of_scope"
    assert len(fake_llm.calls) == 0
    assert len(fake_web.calls) == 0


def test_sse_emits_citations_before_tokens_and_caches_public_queries(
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
                "source_url": "https://manshurat.org/node/14681",
                "text": "مادة 122: تعويض الفصل التعسفي لا يقل عن أجر شهرين عن كل سنة خدمة.",
            }
        ]
    )

    settings = Settings(_env_file=None, enable_redis_cache=True, rag_score_threshold=0.2)
    fake_llm = FakeLLMClient(settings)
    fake_web = FakeWebSearch()
    redis_double = InMemoryAsyncRedis()
    cache = CacheService(enabled=True, client=redis_double)

    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=fake_web,
        llm_client=fake_llm,
        cache_service=cache,
        check_health_dependencies=False,
    )

    query_payload = {
        "query": "ما هو تعويض الفصل التعسفي وفق المادة 122 من قانون العمل؟",
        "mode": "legal_irac",
    }

    with TestClient(app) as client:
        first_resp = client.post("/api/v1/chat", json=query_payload)
        assert first_resp.status_code == 200
        first_events = parse_sse_events(first_resp.text)

        names = [e[0] for e in first_events]
        assert names[0] == "metadata"
        assert names[1] == "citations"
        assert names[2] == "token"
        assert names[-1] == "done"
        assert first_events[0][1]["from_cache"] is False
        assert len(first_events[1][1]["citations"]) == 1
        assert "مادة 122" in first_events[1][1]["citations"][0]["text"]
        assert len(fake_llm.calls) == 1
        assert len(fake_web.calls) == 0

        # Second identical public query must be served from Redis cache (0 extra LLM calls)
        second_resp = client.post("/api/v1/chat", json=query_payload)
        second_events = parse_sse_events(second_resp.text)
        assert second_events[0][1]["from_cache"] is True
        assert second_events[-1][1]["finish_reason"] == "cache_hit"
        assert len(fake_llm.calls) == 1


def test_private_company_query_disables_web_search_and_never_uses_cache(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    memory_vector_store.upsert_private_chunks(
        company_id="delta-co",
        doc_title="عقد توريد دلتا",
        doc_type="contract",
        chunks=["الشرط الجزائي في عقد توريد دلتا هو 10% من قيمة الفاتورة عند التأخير."],
    )

    settings = Settings(_env_file=None, enable_redis_cache=True, rag_score_threshold=0.99)
    fake_llm = FakeLLMClient(settings)
    fake_web = FakeWebSearch()
    redis_double = InMemoryAsyncRedis()
    cache = CacheService(enabled=True, client=redis_double)

    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=fake_web,
        llm_client=fake_llm,
        cache_service=cache,
        check_health_dependencies=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "query": "ما قيمة الشرط الجزائي في عقد توريد دلتا؟",
                "company_id": "delta-co",
            },
        )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[0][1]["used_web_search"] is False
    assert len(fake_web.calls) == 0
    assert len(redis_double.store) == 0
    assert any("عقد توريد دلتا" in c["title"] for c in events[1][1]["citations"])


def test_public_low_score_query_triggers_duckduckgo_fallback(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    settings = Settings(_env_file=None, enable_redis_cache=False, rag_score_threshold=0.65)
    fake_llm = FakeLLMClient(settings)
    fake_web = FakeWebSearch()
    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=fake_web,
        llm_client=fake_llm,
        check_health_dependencies=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={"query": "ما هي شروط رفع دعوى صحة التوقيع في القانون المصري؟"},
        )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[0][1]["used_web_search"] is True
    assert len(fake_web.calls) == 1
    assert any(c["source_type"] == "web_search" for c in events[1][1]["citations"])
    # Web search citations are prioritized first when fallback triggers
    assert events[1][1]["citations"][0]["source_type"] == "web_search"

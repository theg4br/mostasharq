"""Phase 4 end-to-end test exercising the full MostasharQ pipeline and real SSE parsing."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx

from app.core.config import Settings
from app.main import create_app
from app.services.llm_client import LLMClientService
from app.services.vector_store import VectorStoreService
from scripts.clean_and_chunk import run_cleaning_pipeline
from scripts.ingest import ingest_directory
from scripts.scrape_egyptian_law import seed_sample_snapshots
from tests.conftest import FakeEmbeddingService
from tests.test_phase3_chat_pipeline import FakeWebSearch, parse_sse_events


def _build_mock_llama_transport(tokens: list[str]) -> httpx.MockTransport:
    """Simulate a real llama-server OpenAI-compatible SSE stream."""
    sse_lines = []
    for tok in tokens:
        payload = json.dumps({"choices": [{"delta": {"content": tok}}]}, ensure_ascii=False)
        sse_lines.append(f"data: {payload}\n\n")
    sse_lines.append("data: [DONE]\n\n")
    raw_sse = "".join(sse_lines).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert body["cache_prompt"] is True
        return httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=raw_sse,
        )

    return httpx.MockTransport(handler)


def test_full_end_to_end_pipeline_and_real_sse_client(
    tmp_path: Path,
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    # 1. Run automated data pipeline (seed -> clean/chunk -> ingest into Qdrant)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    seed_sample_snapshots(raw_dir)
    run_cleaning_pipeline(raw_dir, processed_dir)
    ingested_count = ingest_directory(processed_dir, vector_store=memory_vector_store)
    assert ingested_count == 6

    # 2. Wire real LLMClientService with MockTransport simulating llama-server SSE
    settings = Settings(_env_file=None, enable_redis_cache=False, rag_score_threshold=0.95)
    mock_http = httpx.AsyncClient(
        transport=_build_mock_llama_transport(
            [
                "### 1) موقفك القانوني إيه بالظبط\n",
                "طبقاً للمادة 122 من قانون العمل وبند عقد شركة النيل، ",
                "لك الحق في التعويض.",
            ]
        )
    )
    real_llm_client = LLMClientService(settings=settings, http_client=mock_http)
    fake_web = FakeWebSearch()

    app = create_app(
        settings=settings,
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        web_search=fake_web,
        llm_client=real_llm_client,
        check_health_dependencies=False,
    )

    with TestClient(app) as client:
        # 3. Upload private contracts for two separate tenants
        r_a = client.post(
            "/api/v1/company/nile-eg/documents",
            files={
                "file": (
                    "nile_hr.txt",
                    "لائحة شركة النيل: في حالة الفصل التعسفي يستحق العامل تعويضاً إضافياً.".encode(
                        "utf-8"
                    ),
                    "text/plain",
                )
            },
            data={"doc_title": "لائحة الموارد البشرية - النيل", "doc_type": "policy"},
        )
        assert r_a.status_code == 201

        r_b = client.post(
            "/api/v1/company/pyramid-eg/documents",
            files={
                "file": (
                    "pyramid_secret.txt",
                    "بند سري خاص بشركة الأهرام حول عمولة المبيعات 25%.".encode("utf-8"),
                    "text/plain",
                )
            },
            data={"doc_title": "سياسة الأهرام السرية", "doc_type": "policy"},
        )
        assert r_b.status_code == 201

        # 4. Ask a colloquial legal question scoped to nile-eg
        chat_resp = client.post(
            "/api/v1/chat",
            json={
                "query": "فصلوني من الشغل في شركة النيل بدون سبب، أعمل إيه بالظبط؟",
                "company_id": "nile-eg",
            },
        )
        assert chat_resp.status_code == 200
        events = parse_sse_events(chat_resp.text)

        assert events[0][0] == "metadata"
        assert events[0][1]["mode"] == "egyptian_colloquial"
        assert events[0][1]["in_scope"] is True
        assert events[0][1]["used_web_search"] is False
        assert len(fake_web.calls) == 0

        assert events[1][0] == "citations"
        citations = events[1][1]["citations"]
        assert any("لائحة الموارد البشرية - النيل" in c["title"] for c in citations)
        assert not any("الأهرام" in c["text"] or "الأهرام" in c["title"] for c in citations)

        token_text = "".join(data["delta"] for name, data in events if name == "token")
        assert "موقفك القانوني" in token_text
        assert "للمادة 122" in token_text
        assert events[-1] == ("done", {"finish_reason": "stop"})

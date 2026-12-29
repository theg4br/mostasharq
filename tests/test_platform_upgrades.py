"""Tests for platform upgrades: compound splitting, document CRUD, auth, and rate limiting."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.input_parser import parse_user_input, split_compound_query
from app.services.vector_store import VectorStoreService
from tests.conftest import FakeEmbeddingService


def test_split_compound_query_splits_two_crimes() -> None:
    parts = split_compound_query("عقوبة السرقة والقتل العمد")
    assert parts == ["عقوبة السرقة", "عقوبة القتل العمد"]

    parsed = parse_user_input("عقوبة السرقة والقتل العمد")
    assert parsed.needs_multidoc is True
    assert parsed.sub_queries == ["عقوبة السرقة", "عقوبة القتل العمد"]


def test_company_document_list_and_delete_are_tenant_isolated(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    app = create_app(
        settings=Settings(_env_file=None, enable_redis_cache=False),
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        check_health_dependencies=False,
    )
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/company/acme/documents",
            files={"file": ("lease.txt", "عقد إيجار تجاري لمدة ثلاث سنوات.".encode("utf-8"), "text/plain")},
            data={"doc_title": "Lease 2026", "doc_type": "contract"},
        )
        assert up.status_code == 201

        # Tenant sees own doc
        own = client.get("/api/v1/company/acme/documents")
        assert own.status_code == 200
        assert own.json()["count"] == 1
        assert own.json()["documents"][0]["doc_title"] == "Lease 2026"

        # Other tenant sees nothing and cannot delete acme's doc
        other = client.get("/api/v1/company/beta/documents")
        assert other.status_code == 200
        assert other.json()["count"] == 0
        denied = client.delete("/api/v1/company/beta/documents/Lease%202026")
        assert denied.status_code == 404

        # Owner deletes cleanly
        deleted = client.delete("/api/v1/company/acme/documents/Lease%202026")
        assert deleted.status_code == 200
        assert deleted.json()["chunks_deleted"] >= 1
        assert client.get("/api/v1/company/acme/documents").json()["count"] == 0


def test_optional_api_key_and_rate_limit_middleware(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    app = create_app(
        settings=Settings(
            _env_file=None,
            enable_redis_cache=False,
            api_key="secret-test-key",
            rate_limit_per_minute=2,
        ),
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        check_health_dependencies=False,
    )
    with TestClient(app) as client:
        # /health stays exempt
        assert client.get("/health").status_code == 200

        # Missing/wrong key -> 401
        assert client.get("/api/v1/company/acme/documents").status_code == 401
        assert (
            client.get(
                "/api/v1/company/acme/documents",
                headers={"X-API-Key": "wrong"},
            ).status_code
            == 401
        )

        # Valid key works up to rate limit then returns 429
        ok_hdr = {"X-API-Key": "secret-test-key"}
        assert client.get("/api/v1/company/acme/documents", headers=ok_hdr).status_code == 200
        assert client.get("/api/v1/company/acme/documents", headers=ok_hdr).status_code == 200
        assert client.get("/api/v1/company/acme/documents", headers=ok_hdr).status_code == 429

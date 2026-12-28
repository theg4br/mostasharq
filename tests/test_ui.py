"""Tests for the RTL Arabic web testing UI served at GET /."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_root_serves_mostasharq_arabic_test_ui() -> None:
    app = create_app(
        settings=Settings(_env_file=None, enable_redis_cache=False),
        check_health_dependencies=False,
    )
    with TestClient(app) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert 'dir="rtl"' in resp.text
    assert "MostasharQ" in resp.text
    assert "/api/v1/chat" in resp.text
    assert "/api/v1/company/" in resp.text

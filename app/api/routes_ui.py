"""Web UI router serving the interactive MostasharQ testing console at GET /."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(tags=["ui"])

INDEX_HTML = Path(__file__).resolve().parents[1] / "static" / "index.html"


@router.get("/", include_in_schema=False)
async def serve_test_ui() -> FileResponse:
    """Serve the local RTL Arabic testing UI if present."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Local test UI is not installed.")
    return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")

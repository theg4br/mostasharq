"""Private company document ingestion router."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from app.core.schemas import DocumentUploadResponse
from app.services.document_parser import DocumentParserService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["documents"])


@router.post(
    "/company/{company_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_company_document(
    company_id: str,
    request: Request,
    file: UploadFile = File(...),
    doc_title: Optional[str] = Form(default=None),
    doc_type: str = Form(default="contract"),
) -> DocumentUploadResponse:
    """Parse, chunk, embed, and index a private company document (PDF/DOCX/TXT)."""
    clean_company_id = company_id.strip()
    if not clean_company_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="company_id must not be empty.",
        )

    parser: DocumentParserService = request.app.state.document_parser
    vector_store: VectorStoreService = request.app.state.vector_store

    filename = file.filename or "document.txt"
    content = await file.read()

    try:
        chunks = parser.parse_and_chunk(filename, content)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    resolved_title = (doc_title or filename).strip() or filename
    resolved_type = doc_type.strip() or "contract"

    chunks_indexed = vector_store.upsert_private_chunks(
        company_id=clean_company_id,
        doc_title=resolved_title,
        doc_type=resolved_type,
        chunks=chunks,
    )

    logger.info(
        "Indexed %d chunks for company_id='%s' doc_title='%s'",
        chunks_indexed,
        clean_company_id,
        resolved_title,
    )

    return DocumentUploadResponse(
        company_id=clean_company_id,
        doc_title=resolved_title,
        doc_type=resolved_type,
        chunks_indexed=chunks_indexed,
    )

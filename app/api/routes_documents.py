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


@router.get("/company/{company_id}/documents")
async def list_company_documents(company_id: str, request: Request) -> dict:
    """List all indexed documents belonging strictly to company_id."""
    clean_company_id = company_id.strip()
    if not clean_company_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="company_id must not be empty.",
        )
    vector_store: VectorStoreService = request.app.state.vector_store
    documents = vector_store.list_private_documents(clean_company_id)
    return {
        "company_id": clean_company_id,
        "count": len(documents),
        "documents": documents,
    }


@router.delete("/company/{company_id}/documents/{doc_title:path}")
async def delete_company_document(
    company_id: str,
    doc_title: str,
    request: Request,
) -> dict:
    """Delete a single company document and all of its chunks from Qdrant."""
    clean_company_id = company_id.strip()
    clean_title = doc_title.strip()
    if not clean_company_id or not clean_title:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="company_id and doc_title must not be empty.",
        )
    vector_store: VectorStoreService = request.app.state.vector_store
    deleted = vector_store.delete_private_document(clean_company_id, clean_title)
    if deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_title}' not found for company '{clean_company_id}'.",
        )
    return {
        "company_id": clean_company_id,
        "doc_title": clean_title,
        "chunks_deleted": deleted,
        "status": "deleted",
    }

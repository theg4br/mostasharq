"""FastAPI application factory and lifespan dependency wiring."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.core.config import Settings, get_settings
from app.services.document_parser import DocumentParserService
from app.services.embeddings import E5EmbeddingService, EmbeddingProvider
from app.services.vector_store import VectorStoreService


def create_app(
    settings: Optional[Settings] = None,
    *,
    embedding_service: Optional[EmbeddingProvider] = None,
    vector_store: Optional[VectorStoreService] = None,
    document_parser: Optional[DocumentParserService] = None,
    check_health_dependencies: bool = True,
) -> FastAPI:
    """Create and configure the MostasharQ FastAPI application."""
    app_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, app_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    resolved_embedder = embedding_service or E5EmbeddingService(
        model_name=app_settings.embedding_model,
        dimension=app_settings.embedding_dim,
    )
    resolved_vector_store = vector_store or VectorStoreService(
        embedding_service=resolved_embedder,
        qdrant_url=app_settings.qdrant_url,
        qdrant_api_key=app_settings.qdrant_api_key,
        public_collection=app_settings.qdrant_public_collection,
        private_collection=app_settings.qdrant_private_collection,
    )
    resolved_parser = document_parser or DocumentParserService()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = app_settings
        application.state.embedding_service = resolved_embedder
        application.state.vector_store = resolved_vector_store
        application.state.document_parser = resolved_parser
        application.state.check_health_dependencies = check_health_dependencies
        yield

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="MostasharQ (مستشارَك) — CPU-first Egyptian legal AI assistant",
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.embedding_service = resolved_embedder
    application.state.vector_store = resolved_vector_store
    application.state.document_parser = resolved_parser
    application.state.check_health_dependencies = check_health_dependencies

    application.include_router(health_router)
    application.include_router(documents_router)
    return application


app = create_app()

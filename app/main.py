"""FastAPI application factory and lifespan dependency wiring."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.api.routes_ui import router as ui_router
from app.core.config import Settings, get_settings
from app.core.security import APISecurityMiddleware
from app.orchestrator.chat_pipeline import ChatPipeline
from app.services.cache import CacheService
from app.services.document_parser import DocumentParserService
from app.services.embeddings import E5EmbeddingService, EmbeddingProvider
from app.services.llm_client import LLMClientService
from app.services.router import QueryRouterService
from app.services.vector_store import VectorStoreService
from app.services.web_search import WebSearchService


def create_app(
    settings: Optional[Settings] = None,
    *,
    embedding_service: Optional[EmbeddingProvider] = None,
    vector_store: Optional[VectorStoreService] = None,
    document_parser: Optional[DocumentParserService] = None,
    router_service: Optional[QueryRouterService] = None,
    web_search: Optional[WebSearchService] = None,
    llm_client: Optional[LLMClientService] = None,
    cache_service: Optional[CacheService] = None,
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
    resolved_router = router_service or QueryRouterService()
    resolved_web_search = web_search or WebSearchService(
        max_results=app_settings.web_search_max_results,
        serper_api_key=app_settings.serper_api_key,
    )
    resolved_llm = llm_client or LLMClientService(settings=app_settings)
    resolved_cache = cache_service or CacheService(
        redis_url=app_settings.redis_url,
        ttl_seconds=app_settings.redis_cache_ttl_seconds,
        enabled=app_settings.enable_redis_cache,
    )
    resolved_pipeline = ChatPipeline(
        settings=app_settings,
        router_service=resolved_router,
        vector_store=resolved_vector_store,
        web_search=resolved_web_search,
        llm_client=resolved_llm,
        cache_service=resolved_cache,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = app_settings
        application.state.embedding_service = resolved_embedder
        application.state.vector_store = resolved_vector_store
        application.state.document_parser = resolved_parser
        application.state.router_service = resolved_router
        application.state.web_search = resolved_web_search
        application.state.llm_client = resolved_llm
        application.state.cache_service = resolved_cache
        application.state.chat_pipeline = resolved_pipeline
        application.state.check_health_dependencies = check_health_dependencies
        if (
            app_settings.preload_embedding_model
            and check_health_dependencies
            and embedding_service is None
            and hasattr(resolved_embedder, "warmup")
        ):
            try:
                resolved_embedder.warmup()
            except Exception as exc:  # pragma: no cover - graceful degradation
                logging.getLogger(__name__).warning("Embedding warmup skipped: %s", exc)
        yield
        await resolved_cache.close()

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
    application.state.router_service = resolved_router
    application.state.web_search = resolved_web_search
    application.state.llm_client = resolved_llm
    application.state.cache_service = resolved_cache
    application.state.chat_pipeline = resolved_pipeline
    application.state.check_health_dependencies = check_health_dependencies

    application.include_router(ui_router)
    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(chat_router)
    application.add_middleware(
        APISecurityMiddleware,
        api_key=app_settings.api_key,
        rate_limit_per_minute=app_settings.rate_limit_per_minute,
    )
    return application


app = create_app()

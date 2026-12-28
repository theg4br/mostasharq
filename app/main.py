"""FastAPI application factory and lifespan dependency wiring."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from app.api.routes_health import router as health_router
from app.core.config import Settings, get_settings


def create_app(
    settings: Optional[Settings] = None,
    *,
    check_health_dependencies: bool = True,
) -> FastAPI:
    """Create and configure the MostasharQ FastAPI application."""
    app_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, app_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = app_settings
        application.state.check_health_dependencies = check_health_dependencies
        yield

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="MostasharQ (مستشارَك) — CPU-first Egyptian legal AI assistant",
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.check_health_dependencies = check_health_dependencies

    application.include_router(health_router)
    return application


app = create_app()

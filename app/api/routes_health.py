"""Health check router for readiness and liveness probes."""

import httpx
from fastapi import APIRouter, Request

from app.core.config import Settings
from app.core.schemas import HealthDependencyStatus, HealthResponse

router = APIRouter(tags=["health"])


async def _check_http_service(url: str, timeout: float = 2.0) -> HealthDependencyStatus:
    """Probe an HTTP dependency with a short timeout."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url)
            if response.status_code < 500:
                return HealthDependencyStatus(status="ok")
            return HealthDependencyStatus(
                status="unavailable",
                detail=f"HTTP {response.status_code}",
            )
    except Exception as exc:  # pragma: no cover - network failure path
        return HealthDependencyStatus(status="unavailable", detail=str(exc))


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Return service health and backing dependency connectivity."""
    settings: Settings = request.app.state.settings
    check_deps: bool = getattr(request.app.state, "check_health_dependencies", True)

    dependencies: dict[str, HealthDependencyStatus] = {}

    if not check_deps:
        dependencies["qdrant"] = HealthDependencyStatus(status="ok", detail="injected")
        dependencies["llama_server"] = HealthDependencyStatus(status="ok", detail="injected")
        dependencies["redis"] = HealthDependencyStatus(
            status="ok" if settings.enable_redis_cache else "disabled"
        )
    else:
        dependencies["qdrant"] = await _check_http_service(
            f"{settings.qdrant_url.rstrip('/')}/readyz"
        )
        dependencies["llama_server"] = await _check_http_service(
            f"{settings.llm_base_url.rstrip('/')}/health"
        )
        if not settings.enable_redis_cache:
            dependencies["redis"] = HealthDependencyStatus(status="disabled")
        else:
            cache_service = getattr(request.app.state, "cache_service", None)
            if cache_service is not None and hasattr(cache_service, "ping"):
                is_up = await cache_service.ping()
                dependencies["redis"] = HealthDependencyStatus(
                    status="ok" if is_up else "unavailable"
                )
            else:
                dependencies["redis"] = HealthDependencyStatus(
                    status="unavailable", detail="cache service not initialized"
                )

    overall = (
        "ok"
        if all(dep.status in ("ok", "disabled") for dep in dependencies.values())
        else "degraded"
    )

    return HealthResponse(
        status=overall,
        app=settings.app_name,
        version=settings.app_version,
        dependencies=dependencies,
    )

"""Optional API key authentication and lightweight in-memory rate limiting middleware."""

from __future__ import annotations

from collections import defaultdict, deque
import hmac
import time
from typing import Deque, Dict, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

EXEMPT_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc"}


class APISecurityMiddleware(BaseHTTPMiddleware):
    """Enforces optional X-API-Key auth and per-IP sliding-window rate limits on /api/*."""

    def __init__(
        self,
        app,
        api_key: Optional[str] = None,
        rate_limit_per_minute: int = 60,
    ) -> None:
        super().__init__(app)
        self._api_key = (api_key or "").strip() or None
        self._limit = max(0, int(rate_limit_per_minute))
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        if path in EXEMPT_PATHS or not path.startswith("/api/"):
            return await call_next(request)

        # 1. Optional API key check (disabled when API_KEY is unset)
        if self._api_key:
            provided = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(provided, self._api_key):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing X-API-Key header."},
                )

        # 2. Optional per-IP rate limit
        if self._limit > 0:
            client_ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            window_start = now - 60.0
            bucket = self._hits[client_ip]
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            if len(bucket) >= self._limit:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please try again shortly."},
                )
            bucket.append(now)

        return await call_next(request)

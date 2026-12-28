"""Optional Redis cache for repeated public legal queries (never caches private company data)."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, Optional

import redis.asyncio as aioredis

from app.services.document_parser import normalize_for_dedup

logger = logging.getLogger(__name__)


class CacheService:
    """Fault-tolerant async Redis cache wrapper."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        ttl_seconds: int = 3600,
        enabled: bool = True,
        client: Optional[Any] = None,
    ) -> None:
        self._enabled = enabled
        self._ttl_seconds = ttl_seconds
        self._client: Optional[Any] = client
        if self._enabled and self._client is None:
            self._client = aioredis.from_url(
                redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )

    @property
    def enabled(self) -> bool:
        return self._enabled and self._client is not None

    @staticmethod
    def build_key(mode: str, query: str, allow_web_search: bool) -> str:
        normalized = normalize_for_dedup(query)
        raw = f"v1:{mode}:{int(allow_web_search)}:{normalized}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"mostasharq:chat:{digest}"

    async def ping(self) -> bool:
        if not self.enabled:
            return False
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    async def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        try:
            raw = await self._client.get(key)
            if not raw:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis cache get failed (continuing without cache): %s", exc)
            return None

    async def set(self, key: str, value: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            payload = json.dumps(value, ensure_ascii=False)
            await self._client.set(key, payload, ex=self._ttl_seconds)
        except Exception as exc:
            logger.warning("Redis cache set failed (continuing without cache): %s", exc)

    async def close(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            try:
                await self._client.aclose()
            except Exception:
                pass

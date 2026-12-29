"""Free DuckDuckGo web search fallback for low-confidence public legal queries."""

from __future__ import annotations

import asyncio
import logging
from typing import List

from ddgs import DDGS

from app.core.schemas import Citation, SourceType
from app.services.harness import score_web_domain

logger = logging.getLogger(__name__)


class WebSearchService:
    """Async wrapper over duckduckgo-search with zero API key requirements."""

    def __init__(self, max_results: int = 3) -> None:
        self._max_results = max_results

    @staticmethod
    def _build_legal_query(query: str) -> str:
        # Strip any internal expansion delimiter before sending to web search
        clean = query.split("—")[0].strip()
        if "مصر" in clean or "المصري" in clean or "egypt" in clean.lower():
            return clean
        return f"{clean} في القانون المصري"

    def _search_sync(self, query: str, max_results: int) -> List[Citation]:
        search_query = self._build_legal_query(query)
        citations: List[Citation] = []
        with DDGS() as ddgs:
            results = None
            for backend in ("google", "auto"):
                try:
                    results = list(
                        ddgs.text(
                            search_query,
                            region="eg-ar",
                            safesearch="off",
                            backend=backend,
                            max_results=max_results,
                        )
                        or []
                    )
                    if results:
                        break
                except Exception as exc:
                    logger.debug("Search backend '%s' failed: %s", backend, exc)
                    continue
            for item in results or []:
                title = " ".join(str(item.get("title") or "نتيجة بحث قانوني").split())
                body = " ".join(str(item.get("body") or item.get("snippet") or "").split())
                href = str(item.get("href") or item.get("link") or "").strip()
                if href.startswith("/"):
                    href = ""
                if not body:
                    continue
                domain_bonus = score_web_domain(href)
                score = min(0.85, round(0.50 + domain_bonus, 4))
                citations.append(
                    Citation(
                        source_type=SourceType.WEB_SEARCH,
                        title=title,
                        text=body,
                        score=score,
                        metadata={"source_url": href, "title": title},
                    )
                )
        citations.sort(key=lambda c: c.score, reverse=True)
        return citations

    async def search(
        self,
        query: str,
        max_results: int | None = None,
        timeout_seconds: float = 15.0,
    ) -> List[Citation]:
        """Run DuckDuckGo text search off the event loop with a strict timeout."""
        limit = max_results or self._max_results
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._search_sync, query, limit),
                timeout=timeout_seconds,
            )
        except Exception as exc:
            logger.warning("DuckDuckGo fallback search failed or timed out: %s", exc)
            return []

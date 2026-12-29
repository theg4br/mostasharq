"""Web search service: Serper.dev (Google Egypt) with free DuckDuckGo fallback."""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from ddgs import DDGS
import httpx

from app.core.schemas import Citation, SourceType
from app.services.harness import score_web_domain

logger = logging.getLogger(__name__)

SERPER_ENDPOINT = "https://google.serper.dev/search"
LOW_QUALITY_DOMAINS = (
    "facebook.com",
    "m.facebook.com",
    "instagram.com",
    "tiktok.com",
    "youtube.com",
    "youtu.be",
    "x.com",
    "twitter.com",
)


class WebSearchService:
    """Async legal web search preferring Serper.dev (Google Egypt gl=eg, hl=ar)."""

    def __init__(
        self,
        max_results: int = 6,
        serper_api_key: Optional[str] = None,
    ) -> None:
        self._max_results = max_results
        self._serper_api_key = (serper_api_key or "").strip() or None

    @staticmethod
    def _build_legal_query(query: str) -> str:
        # Strip any internal expansion delimiter before sending to web search
        clean = query.split("—")[0].strip()
        if "مصر" in clean or "المصري" in clean or "egypt" in clean.lower():
            return clean
        return f"{clean} في القانون المصري"

    async def _search_serper(
        self,
        query: str,
        max_results: int,
        timeout_seconds: float,
    ) -> List[Citation]:
        if not self._serper_api_key:
            return []
        search_query = self._build_legal_query(query)
        payload = {
            "q": search_query,
            "gl": "eg",
            "hl": "ar",
            "num": max_results,
        }
        headers = {
            "X-API-KEY": self._serper_api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(SERPER_ENDPOINT, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        citations: List[Citation] = []
        # Prepend Google's featured answerBox if present
        answer_box = data.get("answerBox") or {}
        box_snippet = " ".join(
            str(answer_box.get("answer") or answer_box.get("snippet") or "").split()
        )
        if box_snippet:
            box_title = " ".join(
                str(answer_box.get("title") or "ملخص Google").split()
            )
            box_link = str(answer_box.get("link") or "").strip()
            citations.append(
                Citation(
                    source_type=SourceType.WEB_SEARCH,
                    title=box_title,
                    text=box_snippet,
                    score=0.92,
                    metadata={"source_url": box_link, "title": box_title, "provider": "serper"},
                )
            )

        for item in (data.get("organic") or []):
            title = " ".join(str(item.get("title") or "نتيجة بحث قانوني").split())
            body = " ".join(str(item.get("snippet") or "").split())
            href = str(item.get("link") or "").strip()
            if not body:
                continue
            href_low = href.lower()
            if any(bad in href_low for bad in LOW_QUALITY_DOMAINS):
                continue
            domain_bonus = score_web_domain(href)
            score = min(0.90, round(0.60 + domain_bonus, 4))
            citations.append(
                Citation(
                    source_type=SourceType.WEB_SEARCH,
                    title=title,
                    text=body,
                    score=score,
                    metadata={"source_url": href, "title": title, "provider": "serper"},
                )
            )
            if len(citations) >= max_results:
                break

        citations.sort(key=lambda c: c.score, reverse=True)
        return citations[:max_results]

    @staticmethod
    async def _enrich_top_result(citations: List[Citation], timeout_seconds: float = 3.5) -> List[Citation]:
        """Fetch clean readable text from the top trusted legal result so answers see full statutory text."""
        if not citations:
            return citations
        top = citations[0]
        url = str(top.metadata.get("source_url") or "").strip()
        if not url.startswith(("http://", "https://")) or score_web_domain(url) <= 0:
            return citations
        try:
            async with httpx.AsyncClient(
                timeout=timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": "MostasharQ-LegalResearch/1.0"},
            ) as client:
                resp = await client.get(url)
                if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                    return citations
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(resp.text, "lxml")
            for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
                tag.decompose()
            container = soup.find("article") or soup.find("main") or soup.body or soup
            paras = [
                " ".join(p.get_text(" ", strip=True).split())
                for p in container.find_all("p")
            ]
            paras = [p for p in paras if len(p) >= 45]
            text = " ".join(paras) if paras else " ".join(container.get_text(" ", strip=True).split())
            if len(text) > len(top.text) + 120:
                enriched = top.model_copy(update={"text": text[:1400]})
                return [enriched] + citations[1:]
        except Exception as exc:
            logger.debug("Top-1 reader skipped for %s: %s", url, exc)
        return citations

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
                        metadata={"source_url": href, "title": title, "provider": "ddgs"},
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
        """Search Google Egypt via Serper.dev when configured, falling back to ddgs."""
        limit = max_results or self._max_results
        if self._serper_api_key:
            try:
                hits = await self._search_serper(query, limit, timeout_seconds)
                if hits:
                    return await self._enrich_top_result(hits)
            except Exception as exc:
                logger.warning("Serper search failed, falling back to ddgs: %s", exc)

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._search_sync, query, limit),
                timeout=timeout_seconds,
            )
        except Exception as exc:
            logger.warning("DuckDuckGo fallback search failed or timed out: %s", exc)
            return []

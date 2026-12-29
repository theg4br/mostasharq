"""Core chat pipeline coordinating guardrail, cache, RAG, fallback, citation injection, and LLM stream."""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from app.core.config import (
    EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
    LEGAL_IRAC_SYSTEM_PROMPT,
    Settings,
)
from app.core.schemas import ChatMetadata, ChatRequest, Citation
from app.services.cache import CacheService
from app.services.llm_client import LLMClientService
from app.services.router import QueryRouterService, ResolvedMode
from app.services.vector_store import VectorStoreService
from app.services.web_search import WebSearchService

logger = logging.getLogger(__name__)

# Keep injected LLM context compact (~550-650 Arabic tokens) to cut CPU TTFT in half and prevent 3B drift
MAX_CONTEXT_CHARS = 1900
MAX_PER_CITATION_CHARS = 650

SSEEvent = Tuple[str, Dict[str, Any]]


def get_system_prompt(mode: ResolvedMode) -> str:
    """Return the exact trained system prompt for the selected response mode."""
    if mode == "egyptian_colloquial":
        return EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    return LEGAL_IRAC_SYSTEM_PROMPT


def format_legal_context(
    citations: List[Citation],
    max_chars: int = MAX_CONTEXT_CHARS,
    max_per_citation: int = MAX_PER_CITATION_CHARS,
) -> str:
    """Format verbatim legal citations as compact numbered blocks for grounded 3B reasoning."""
    if not citations:
        return "لا توجد نصوص قانونية أو أحكام مرفقة مطابقة لهذا السؤال في قاعدة البيانات الحالية."

    blocks: List[str] = []
    used = 0
    for idx, citation in enumerate(citations, start=1):
        excerpt = citation.text.strip()
        if len(excerpt) > max_per_citation:
            excerpt = excerpt[:max_per_citation].rsplit(" ", 1)[0] + "..."
        block = f"[سند {idx} | {citation.title}]\n{excerpt}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n---\n\n".join(blocks)


def build_structured_user_prompt(
    query: str,
    citations: List[Citation],
    mode: ResolvedMode,
) -> str:
    """Build a structured prompt skeleton so the 3B model produces deep, grounded, non-repetitive answers."""
    context_block = format_legal_context(citations)

    if not citations:
        no_source_rule = (
            "تنبيه مهم: لم يتم العثور على سند قانوني مرفق. "
            "اذكر بوضوح أنه لا يوجد نص قانوني مرفق كافٍ في قاعدة البيانات الحالية "
            "ولا تخترع أرقام مواد أو وقائع أو قضايا وهمية."
        )
    else:
        no_source_rule = (
            "قواعد صارمة:\n"
            "- التزم التزاماً تاماً بالسند القانوني المرفق فقط ولا تخترع أرقام مواد غير واردة فيه.\n"
            "- ممنوع تماماً اختلاق وقائع أو قضايا أو أسماء شركات أو أشخاص غير مذكورة في سؤال المستخدم.\n"
            "- إذا كان سؤال المستخدم عاماً (مثل الاستفسار عن قانون)، اشرح القانون مباشرة بدون اختلاق قصة أو قسم للوقائع."
        )

    if mode == "egyptian_colloquial":
        skeleton = (
            "اكتب ردك بالعامية المصرية البسيطة والمفصّلة والعملية في 3 أجزاء واضحة:\n"
            "### 1) موقفك القانوني إيه بالظبط\n"
            "### 2) الخطوات العملية بالترتيب\n"
            "### 3) نقاط مهمة تاخد بالك منها"
        )
    else:
        skeleton = (
            "نظّم إجابتك باللغة العربية الفصحى القانونية الدقيقة بعمق وتفصيل في 3 محاور واضحة:\n"
            "### 1) التكييف القانوني للواقعة\n"
            "### 2) التحليل التفصيلي (تطبيق القاعدة القانونية وشروطها واستثناءاتها)\n"
            "### 3) النتيجة القانونية والخطوات العملية أو سبل الطعن"
        )

    return (
        f"السند القانوني المرفق:\n{context_block}\n\n"
        f"سؤال المستخدم:\n{query.strip()}\n\n"
        f"{no_source_rule}\n"
        f"{skeleton}"
    )


class ChatPipeline:
    """Coordinates guardrail -> cache -> RAG -> web fallback -> citation injection -> LLM stream."""

    def __init__(
        self,
        settings: Settings,
        router_service: QueryRouterService,
        vector_store: VectorStoreService,
        web_search: WebSearchService,
        llm_client: LLMClientService,
        cache_service: Optional[CacheService] = None,
    ) -> None:
        self._settings = settings
        self._router = router_service
        self._vector_store = vector_store
        self._web_search = web_search
        self._llm = llm_client
        self._cache = cache_service

    async def stream_response(self, request: ChatRequest) -> AsyncIterator[SSEEvent]:
        """Yield `(event_name, data_dict)` pairs for Server-Sent Events streaming."""
        # 1. Pre-LLM Scope Guardrail & Mode Detection (zero CPU/LLM waste)
        decision = self._router.route(
            query=request.query,
            requested_mode=request.mode,
            has_company_context=request.company_id is not None,
        )
        if not decision.in_scope:
            meta = ChatMetadata(
                mode=decision.mode,
                in_scope=False,
                from_cache=False,
                used_web_search=False,
                company_id=request.company_id,
                citation_count=0,
            )
            yield ("metadata", meta.model_dump())
            yield ("citations", {"citations": []})
            yield ("token", {"delta": decision.refusal_message or ""})
            yield ("done", {"finish_reason": "out_of_scope"})
            return

        # 2. Optional Redis Cache (STRICTLY public queries only — never cache company_id queries)
        is_public_query = request.company_id is None
        cache_key: Optional[str] = None
        if is_public_query and self._cache is not None and self._cache.enabled:
            cache_key = self._cache.build_key(
                mode=decision.mode,
                query=request.query,
                allow_web_search=bool(request.allow_web_search),
            )
            cached = await self._cache.get(cache_key)
            if cached is not None:
                cached_citations = cached.get("citations") or []
                meta = ChatMetadata(
                    mode=decision.mode,
                    in_scope=True,
                    from_cache=True,
                    used_web_search=bool(cached.get("used_web_search", False)),
                    company_id=None,
                    citation_count=len(cached_citations),
                )
                yield ("metadata", meta.model_dump())
                yield ("citations", {"citations": cached_citations})
                yield ("token", {"delta": str(cached.get("answer") or "")})
                yield ("done", {"finish_reason": "cache_hit"})
                return

        # 3. Hybrid Qdrant Retrieval (public top_k=3 + tenant-isolated private top_k=2)
        raw_citations, best_score = self._vector_store.search_all(
            query=request.query,
            company_id=request.company_id,
            public_top_k=self._settings.rag_public_top_k,
            private_top_k=self._settings.rag_private_top_k,
        )

        # Strict relevance filtering: NEVER pollute the 3B model with irrelevant low-score public chunks
        threshold = self._settings.rag_score_threshold
        citations = [
            c
            for c in raw_citations
            if c.source_type.value == "private_case" or c.score >= threshold
        ]

        # 4. Privacy-Safe DuckDuckGo Fallback
        # Trigger ONLY when allow_web_search=True AND best Qdrant score < RAG_SCORE_THRESHOLD (0.65)
        used_web_search = False
        if request.allow_web_search and best_score < threshold:
            web_citations = await self._web_search.search(
                request.query,
                max_results=self._settings.web_search_max_results,
            )
            if web_citations:
                used_web_search = True
                citations.extend(web_citations)

        # 5. Instant Citation Injection (<1s before llama-server starts generating)
        serialized_citations = [c.model_dump(mode="json") for c in citations]
        meta = ChatMetadata(
            mode=decision.mode,
            in_scope=True,
            from_cache=False,
            used_web_search=used_web_search,
            company_id=request.company_id,
            citation_count=len(serialized_citations),
        )
        yield ("metadata", meta.model_dump())
        yield ("citations", {"citations": serialized_citations})

        # 6. Structured Prompt Skeleton & Streaming from llama-server
        system_prompt = get_system_prompt(decision.mode)
        user_prompt = build_structured_user_prompt(
            query=request.query,
            citations=citations,
            mode=decision.mode,
        )

        collected_tokens: List[str] = []
        try:
            async for delta in self._llm.stream_chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=request.max_tokens,
            ):
                collected_tokens.append(delta)
                yield ("token", {"delta": delta})
        except Exception as exc:
            logger.exception("LLM streaming failed: %s", exc)
            yield (
                "error",
                {"detail": "تعذر الاتصال بمحرك الذكاء الاصطناعي المحلي (llama-server). يرجى المحاولة لاحقاً."},
            )
            yield ("done", {"finish_reason": "error"})
            return

        # 7. Store completed public response in Redis cache
        full_answer = "".join(collected_tokens).strip()
        if cache_key and full_answer and self._cache is not None and self._cache.enabled:
            await self._cache.set(
                cache_key,
                {
                    "mode": decision.mode,
                    "used_web_search": used_web_search,
                    "citations": serialized_citations,
                    "answer": full_answer,
                },
            )

        yield ("done", {"finish_reason": "stop"})

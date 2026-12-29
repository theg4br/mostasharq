"""Core chat pipeline coordinating guardrail, cache, RAG harness, fallback, verification, and LLM stream."""

from __future__ import annotations

import inspect
import logging
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from app.core.config import (
    EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
    LEGAL_IRAC_SYSTEM_PROMPT,
    Settings,
)
from app.core.schemas import ChatMetadata, ChatRequest, Citation
from app.services.cache import CacheService
from app.services.harness import (
    audit_grounding,
    build_no_evidence_reply,
    contextualize_query,
    expand_legal_query,
    format_grounded_evidence,
    merge_and_rank_citations,
)
from app.services.input_parser import ParsedInput, parse_user_input
from app.services.llm_client import LLMClientService
from app.services.router import QueryRouterService, ResolvedMode
from app.services.vector_store import VectorStoreService
from app.services.web_search import WebSearchService

logger = logging.getLogger(__name__)

# Allow richer grounded legal context (~800-950 Arabic tokens) including statutes + real court cases
MAX_CONTEXT_CHARS = 2800
MAX_PER_CITATION_CHARS = 800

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
    """Format authority-labeled, sentence-truncated legal citations with verified facts header."""
    return format_grounded_evidence(
        citations=citations,
        max_chars=max_chars,
        max_per_citation=max_per_citation,
    )


def build_structured_user_prompt(
    query: str,
    citations: List[Citation],
    mode: ResolvedMode,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    intent_directive: str = "",
) -> str:
    """Build a natural, grounded prompt with verified reference anchors for the 3B model."""
    context_block = format_legal_context(citations, max_chars=max_context_chars)

    if not citations:
        grounding_rule = (
            "أجب بوضوح وموضوعية دون اختلاق أرقام مواد أو أحكام غير موثقة. "
            "إذا كان السؤال يحتاج نصاً قانونياً محدداً غير متوفر فاذكر ذلك بصراحة."
        )
    else:
        grounding_rule = (
            "اعتمد على المصادر التي تجيب مباشرةً عن سؤال المستخدم فقط، وتجاهل أي مصدر غير مرتبط بالسؤال. "
            "لا تخترع أرقام مواد غير موجودة."
        )

    style_hint = (
        "أجب بأسلوب مهني هادئ وواضح بالعامية المصرية المهذبة (بدون ألفاظ شعبية مثل «يا باشا» أو مبالغات)، "
        "ومن غير قالب ثابت أو مقدمات محفوظة؛ التزم بالمعنى القانوني الدقيق وفرّق بوضوح بين المشتكي والمشكو ضده."
        if mode == "egyptian_colloquial"
        else "أجب بلغة عربية فصحى رصينة ومرنة ومباشرة تناسب طبيعة السؤال دون قالب أو عناوين محفوظة (لا تبدأ بـ «مقدمة:» أو «وفقاً للسند القانوني المرفق» إلا عند الحاجة). "
        "اجعل شكل الإجابة مرناً حسب السؤال: فقرة مركزة للأسئلة المباشرة، أو نقاط منظمة عند تعدد الحالات والشروط والعقوبات."
    )

    directive_block = f"\nتوجيه خاص بنوع السؤال: {intent_directive.strip()}" if intent_directive.strip() else ""
    return (
        (f"السند القانوني المرفق:\n{context_block}\n\n" if citations else "")
        + f"سؤال المستخدم:\n{query.strip()}\n\n"
        f"{grounding_rule}\n"
        f"{style_hint}{directive_block}"
    )


class ChatPipeline:
    """Coordinates guardrail -> cache -> retrieval harness -> citation injection -> LLM stream -> audit."""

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
        self._llm_accepts_temperature = (
            "temperature" in inspect.signature(llm_client.stream_chat).parameters
        )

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

        if decision.direct_reply is not None:
            meta = ChatMetadata(
                mode=decision.mode,
                in_scope=True,
                from_cache=False,
                used_web_search=False,
                company_id=request.company_id,
                citation_count=0,
            )
            yield ("metadata", meta.model_dump())
            yield ("citations", {"citations": []})
            yield ("token", {"delta": decision.direct_reply})
            yield ("done", {"finish_reason": "stop"})
            return

        # 2. Optional Redis Cache (STRICTLY single-turn public queries only)
        is_public_query = request.company_id is None and not request.history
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

        history_dicts = (
            [{"role": m.role, "content": m.content} for m in request.history]
            if request.history
            else None
        )

        # 3. Input Understanding Layer + Deterministic Retrieval Harness
        parsed: ParsedInput = parse_user_input(request.query, history=history_dicts)
        contextual_query = contextualize_query(parsed.normalized_query, history=history_dicts)
        retrieval_query = expand_legal_query(contextual_query)
        if parsed.retrieval_hint and parsed.retrieval_hint not in retrieval_query:
            retrieval_query = f"{retrieval_query} {parsed.retrieval_hint}".strip()

        public_top_k = self._settings.rag_public_top_k
        if parsed.needs_multidoc:
            public_top_k = max(public_top_k, 4)

        raw_citations: List[Citation] = []
        best_score = 0.0
        use_public_rag = self._settings.enable_rag or request.company_id is not None

        if use_public_rag:
            raw_citations, best_score = self._vector_store.search_all(
                query=retrieval_query,
                company_id=request.company_id,
                public_top_k=public_top_k if self._settings.enable_rag else 0,
                private_top_k=self._settings.rag_private_top_k,
            )

        threshold = self._settings.rag_score_threshold
        min_qdrant_floor = min(threshold, 0.65)

        # 4. Web Search (Primary source when ENABLE_RAG=false, fallback otherwise; disabled for company_id)
        # Skip unnecessary web searches for meta/conversational messages that don't need legal citations
        is_meta_chat = bool(
            parsed.intent == "general_legal_qa"
            and not parsed.detected_laws
            and not parsed.article_numbers
            and re.search(
                r"(?:chatgpt|شات\s*جي\s*بي\s*تي|الفرق\s+بينك|مقارنة\s+بينك|انت\s+ازاي|أنت\s+إزاي|بتشتغل\s+إزاي|بتشتغل\s+ازاي|تمام\s+فهمت|فهمت\s+شكراً|فهمت\s+شكرا)",
                parsed.normalized_query,
                re.I,
            )
        )
        web_citations: List[Citation] = []
        used_web_search = False
        should_search_web = (
            request.allow_web_search
            and not is_meta_chat
            and (
                (not self._settings.enable_rag and request.company_id is None)
                or best_score < threshold
            )
        )
        if should_search_web:
            if parsed.sub_queries:
                combined_web: List[Citation] = []
                per_sub = max(2, self._settings.web_search_max_results // len(parsed.sub_queries))
                for sq in parsed.sub_queries[:2]:
                    combined_web.extend(await self._web_search.search(sq, max_results=per_sub))
                web_citations = combined_web
            else:
                web_citations = await self._web_search.search(
                    contextual_query,
                    max_results=self._settings.web_search_max_results,
                )
            if web_citations:
                used_web_search = True

        # Deduplicate and rank merged evidence so authority beats noise
        citations = merge_and_rank_citations(
            qdrant_citations=raw_citations,
            web_citations=web_citations,
            best_qdrant_score=best_score,
            high_confidence_threshold=self._settings.rag_high_confidence_threshold,
            min_qdrant_floor=min_qdrant_floor,
        )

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

        # 5b. Zero-Evidence Safe Abstention (prevent hallucination for legal questions; allow meta chat)
        if not citations and not is_meta_chat and self._settings.strict_grounding_abstention:
            yield ("token", {"delta": build_no_evidence_reply(decision.mode)})
            yield ("verification", {"grounded": True, "cited_articles": [], "verified_articles": [], "unverified_articles": [], "warning_note": None})
            yield ("done", {"finish_reason": "no_evidence"})
            return

        # 6. Structured Prompt Skeleton & Streaming from llama-server
        system_prompt = get_system_prompt(decision.mode)
        user_prompt = build_structured_user_prompt(
            query=parsed.normalized_query,
            citations=citations,
            mode=decision.mode,
            max_context_chars=self._settings.rag_max_context_chars,
            intent_directive=parsed.prompt_directive,
        )

        llm_kwargs: Dict[str, Any] = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_tokens": request.max_tokens,
            "history": history_dicts,
        }
        if self._llm_accepts_temperature:
            llm_kwargs["temperature"] = (
                self._settings.llm_formal_temperature
                if decision.mode == "legal_irac"
                else self._settings.llm_temperature
            )

        collected_tokens: List[str] = []
        try:
            async for delta in self._llm.stream_chat(**llm_kwargs):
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

        # 7. Post-Generation Grounding Audit (flag any unverified article citations)
        full_answer = "".join(collected_tokens).strip()
        audit = audit_grounding(full_answer, citations, mode=decision.mode)
        if audit.warning_note:
            yield ("token", {"delta": audit.warning_note})
            full_answer = f"{full_answer}{audit.warning_note}"

        yield ("verification", audit.to_dict())

        # 8. Store completed grounded public response in Redis cache
        if (
            cache_key
            and full_answer
            and audit.grounded
            and self._cache is not None
            and self._cache.enabled
        ):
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

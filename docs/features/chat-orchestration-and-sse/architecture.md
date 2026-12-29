# Chat Orchestration & SSE Streaming Architecture

## Execution Pipeline (`app/orchestrator/chat_pipeline.py`)
1. **Scope Guardrail & Mode Routing (`router.py`)**: Rejects non-legal queries before any vector search or LLM inference; handles instant greetings/identity replies; detects `legal_irac` (formal) vs `egyptian_colloquial` (Egyptian dialect) when `mode="auto"`.
2. **Public Query Cache (`cache.py`)**: Checked only for single-turn public queries (`company_id is None` and empty `history`). Cache hits emit `metadata`, `citations`, `token`, and `done` immediately with zero CPU LLM load. Only verified (`grounded=True`) answers are written to cache.
3. **Deterministic Retrieval Harness (`harness.py` + `vector_store.py`)**:
   - **Multi-turn contextualization**: Enriches short/anaphoric follow-up questions with the previous user turn's legal topic before retrieval.
   - **Colloquial-to-MSA expansion**: Appends formal Egyptian statutory terms for retrieval only so `multilingual-e5-small` matches statutes reliably from colloquial queries.
   - **Exact article lookup**: Directly filters Qdrant on `article_number` payload whenever a query cites specific articles, merging exact hits ahead of hybrid-reranked dense results and Court of Cassation / SCC precedents.
4. **Privacy-Safe Web Fallback & Authority Merging (`web_search.py` + `harness.py`)**: Triggered strictly when `allow_web_search=True` AND `best_score < RAG_SCORE_THRESHOLD` (`0.90`). Web results are ranked by trusted Egyptian legal domains (`manshurat.org`, `cc.gov.eg`, `egypt.gov.eg`, etc.), deduplicated via token Jaccard similarity, and merged without letting web noise override high-confidence Qdrant statutes (`>= 0.78`).
5. **Instant Citation Injection & Zero-Evidence Abstention**: Emits `event: metadata` and `event: citations` before calling `llama-server` (<1s perceived latency). When `strict_grounding_abstention=True` and zero evidence is retrieved, returns an honest deterministic abstention (`finish_reason: "no_evidence"`) with zero LLM hallucination risk.
6. **Verified-Fact Prompt Packing & Mode-Tuned Streaming (`llm_client.py`)**: Packs authority-labeled, sentence-truncated evidence blocks topped with an explicit verified-references header (exact article and case numbers), using `cache_prompt=True` and stricter formal temperature (`0.15` for `legal_irac`, `0.25` for `egyptian_colloquial`).
7. **Post-Generation Grounding Audit (`harness.py`)**: Extracts all article numbers cited in the model's answer and verifies them against retrieved evidence. Flags any unverified article numbers inline, emits `event: verification`, and skips Redis caching for ungrounded outputs.

## SSE Event Contract (`POST /api/v1/chat`)
- `event: metadata` -> `ChatMetadata` JSON (`mode`, `in_scope`, `from_cache`, `used_web_search`, `company_id`, `citation_count`)
- `event: citations` -> `{"citations": [Citation, ...]}`
- `event: token` -> `{"delta": "..."}`
- `event: verification` -> `{"grounded": bool, "cited_articles": [...], "verified_articles": [...], "unverified_articles": [...], "warning_note": str | null}`
- `event: error` -> `{"detail": "..."}` (only on upstream failure)
- `event: done` -> `{"finish_reason": "stop" | "out_of_scope" | "cache_hit" | "no_evidence" | "error"}`

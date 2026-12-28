# Chat Orchestration & SSE Streaming Architecture

## Execution Pipeline (`app/orchestrator/chat_pipeline.py`)
1. **Scope Guardrail & Mode Routing (`router.py`)**: Rejects non-legal queries before any vector search or LLM inference; detects `legal_irac` (formal) vs `egyptian_colloquial` (Egyptian dialect) when `mode="auto"`.
2. **Public Query Cache (`cache.py`)**: Checked only when `company_id is None`. Cache hits emit `metadata`, `citations`, `token`, and `done` immediately with zero CPU LLM load.
3. **Hybrid Tenant-Aware Retrieval (`vector_store.py`)**: Searches `egyptian_law_public` (`top_k=3`) and, if `company_id` is set, `company_private_cases` (`top_k=2`) filtered strictly by `company_id`.
4. **Privacy-Safe Web Fallback (`web_search.py`)**: Triggered strictly when `allow_web_search=True` AND `best_score < RAG_SCORE_THRESHOLD` (`0.65`).
5. **Instant Citation Injection**: Emits `event: metadata` and `event: citations` containing verbatim legal articles/rulings before calling `llama-server` (<1s perceived latency).
6. **Structured Prompt Skeleton & Streaming (`llm_client.py`)**: Grounds the 3B model strictly in the injected context with `cache_prompt=True` and tuned sampling (`max_tokens=768`, `temperature=0.25`, `top_p=0.9`, `min_p=0.05`, `repeat_penalty=1.12`, `repeat_last_n=128`), streaming tokens via `event: token` and finishing with `event: done`.

## SSE Event Contract (`POST /api/v1/chat`)
- `event: metadata` -> `ChatMetadata` JSON (`mode`, `in_scope`, `from_cache`, `used_web_search`, `company_id`, `citation_count`)
- `event: citations` -> `{"citations": [Citation, ...]}`
- `event: token` -> `{"delta": "..."}`
- `event: error` -> `{"detail": "..."}` (only on upstream failure)
- `event: done` -> `{"finish_reason": "stop" | "out_of_scope" | "cache_hit" | "error"}`

# Phase 3: Guardrails, Orchestration & Streaming Chat

## Objective
Implement the complete low-latency chat pipeline maximizing the local `Qwen2.5-3B-Instruct.Q4_K_M.gguf` model on CPU: pre-LLM scope guardrail and dialect routing, privacy-safe DuckDuckGo fallback, optional Redis caching for public queries, streaming `llama-server` client with KV-cache prompt reuse, and `POST /api/v1/chat` SSE endpoint.

## Scope
- `app/services/router.py`: Pre-LLM legal scope guardrail and `legal_irac` vs `egyptian_colloquial` mode detector.
- `app/services/web_search.py`: Async-safe free DuckDuckGo fallback for low-confidence public queries.
- `app/services/cache.py`: Fault-tolerant optional Redis cache strictly limited to public queries.
- `app/services/llm_client.py`: Async `httpx` SSE client for `llama-server` `/v1/chat/completions` with CPU-tuned sampling and `cache_prompt: true`.
- `app/orchestrator/chat_pipeline.py`: End-to-end orchestration with instant verbatim citation injection and structured prompt skeletons.
- `app/api/routes_chat.py`: `POST /api/v1/chat` SSE streaming endpoint.

## Exit Criteria
- Out-of-scope queries are rejected in Python with zero calls to `llama-server` or Qdrant.
- Citations are emitted over SSE before LLM generation starts.
- Private (`company_id`) queries never hit Redis cache and never invoke DuckDuckGo by default.
- All Phase 3 tests pass cleanly.

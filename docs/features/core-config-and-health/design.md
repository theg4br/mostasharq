# Core Configuration, Schemas, and Health Endpoint

## Configuration (`app/core/config.py`)
- Uses `pydantic-settings` (`BaseSettings`) with `.env` file support and case-insensitive environment variables.
- Encapsulates all runtime knobs:
  - `llama-server` endpoint and generation defaults (`max_tokens=768`, `temperature=0.25`, `top_p=0.9`, `min_p=0.05`, `repeat_penalty=1.12`, `repeat_last_n=128`).
  - Qdrant connection, collection names (`egyptian_law_public`, `company_private_cases`), embedding model (`intfloat/multilingual-e5-small`, 384-dim), and retrieval thresholds (`top_k=3` public, `top_k=2` private, `RAG_SCORE_THRESHOLD=0.65`).
  - Optional Redis cache configuration (`ENABLE_REDIS_CACHE`, `REDIS_URL`, `REDIS_CACHE_TTL_SECONDS`).
- Exports exact trained system prompts for `legal_irac` and `egyptian_colloquial`.

## Schemas (`app/core/schemas.py`)
- `ResponseMode`: `"auto"`, `"legal_irac"`, `"egyptian_colloquial"`.
- `SourceType`: `"constitution"`, `"statute"`, `"public_case"`, `"private_case"`, `"web_search"`.
- `Citation`: Exact verbatim legal text plus structured source metadata and relevance score.
- `ChatRequest`: Enforces privacy default — when `company_id` is provided and `allow_web_search` is not explicitly set, `allow_web_search` defaults to `False`.
- `DocumentUploadResponse` and `HealthResponse`.

## Health Check (`GET /health`)
- Returns HTTP `200` with overall status (`"ok"` or `"degraded"`) and individual status for Qdrant, `llama-server`, and Redis (when enabled).
- Uses short timeouts so health probes never block.

# Web Test UI (`GET /`)

## Objective
Provide a zero-build, RTL Arabic testing console served directly by FastAPI at `GET /` for interactive verification of MostasharQ's SSE chat streaming, citation injection, response modes, privacy rules, Redis caching, and private company document ingestion.

## Components
- `app/static/index.html`: Self-contained RTL Arabic single-page test studio using native `fetch` streaming to parse SSE events (`metadata`, `citations`, `token`, `error`, `done`) from `POST /api/v1/chat`, live health polling (`GET /health`), and multipart upload (`POST /api/v1/company/{company_id}/documents`).
- `app/api/routes_ui.py`: Serves `app/static/index.html` at `GET /`.

## Capabilities
- Real-time latency telemetry (`Time-to-Citations`, `TTFT`, `Total Time`, `Cache Hit`, `Web Search`).
- Mode switcher (`auto`, `legal_irac`, `egyptian_colloquial`) and `max_tokens` slider.
- Privacy-aware `company_id` scoping (automatically disables `allow_web_search` by default when `company_id` is populated).
- One-click legal & out-of-scope test presets.

# Phase 1: Foundation & Core Infrastructure

## Objective
Establish the modular repository layout, typed configuration, shared Pydantic schemas, FastAPI application factory with lifespan dependency wiring, health-check endpoint, and CPU-first Docker deployment stack (`qdrant`, `llama-server`, `redis`, `api`).

## Scope
- Repository package structure (`app/core`, `app/services`, `app/orchestrator`, `app/api`, `scripts`, `tests`).
- Environment-driven settings (`app/core/config.py`) tuned for `Qwen2.5-3B-Instruct.Q4_K_M.gguf` on CPU.
- Shared request/response contracts (`app/core/schemas.py`).
- Health endpoint (`GET /health`) reporting service and dependency status gracefully.
- Containerization (`Dockerfile`, `docker-compose.yml`) with optimized `llama-server` CPU flags.

## Exit Criteria
- All configuration defaults match the MostasharQ 3B CPU-first specification.
- `GET /health` responds reliably even when external services are unavailable.
- Unit tests pass cleanly on local Python 3.12 environment.

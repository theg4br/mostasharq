# MostasharQ (مستشارَك)

A production-ready, modular, **CPU-first** AI legal assistant for **Egyptian Law**, engineered to maximize accuracy, depth, and speed from the local fine-tuned **Gemma 3 4B** model (`Gemma3-4B-It.Q4_K_M.gguf`) at **zero paid LLM API cost and zero GPU hosting cost**.

---

## Core Architecture

- **Local 4B LLM (`llama-server`)**: Serves [`theg4br/MostasharQ-Gemma3-4B-Egyptian-Law-GGUF`](https://huggingface.co/theg4br/MostasharQ-Gemma3-4B-Egyptian-Law-GGUF) (`Gemma3-4B-It.Q4_K_M.gguf`, ~2.4 GB) over OpenAI-compatible `/v1/chat/completions` with Gemma 3 `system`-role folding, Flash Attention, `q8_0` KV-cache quantization, and `cache_prompt: true` for fast CPU Time-To-First-Token.
- **Exact Citation Injection**: Python injects verbatim Egyptian Constitution articles, statutes, Court of Cassation rulings, or private company document excerpts directly via SSE (`event: citations`) **before** the LLM streams its analysis (`event: token`).
- **Pre-LLM Guardrail & Dialect Router**: Rejects non-legal queries in Python (<1 ms, zero CPU/LLM waste) and routes between:
  - `legal_irac` — Formal legal Arabic (IRAC analysis).
  - `egyptian_colloquial` — Clear, practical Egyptian colloquial Arabic.
- **Multi-Tenant Qdrant RAG (`intfloat/multilingual-e5-small`, 384-dim)**:
  - `egyptian_law_public`: Constitution, statutes, and public Court of Cassation rulings (`top_k=3`).
  - `company_private_cases`: Strictly tenant-isolated via Qdrant `Filter` on `company_id` (`top_k=2`).
- **Privacy-First Fallback & Caching**:
  - `allow_web_search` defaults to **`False`** when `company_id` is present so confidential company queries are never sent to external search.
  - Free `duckduckgo-search` fallback triggers only when `allow_web_search=True` **and** the best Qdrant score is below `RAG_SCORE_THRESHOLD` (`0.65`).
  - Optional Redis cache serves repeated **public** legal queries instantly and never caches private company queries.

---

## Quick Start (Docker Compose — Recommended)

### 1. Download the GGUF Model
```bash
mkdir -p models
curl -L \
  "https://huggingface.co/theg4br/MostasharQ-Gemma3-4B-Egyptian-Law-GGUF/resolve/main/Gemma3-4B-It.Q4_K_M.gguf" \
  -o models/Gemma3-4B-It.Q4_K_M.gguf
```

### 2. Configure Environment
```bash
cp .env.example .env
# Set LLAMA_THREADS to your physical CPU core count (e.g., 4 or 8)
```

### 3. Start the Stack (`qdrant`, `llama-server`, `redis`, `api`)
```bash
docker compose up -d --build
curl http://localhost:8000/health
```

---

## Automated Egyptian Legal Data Pipeline

### Option A: Live Scrape -> Clean & Legal-Chunk -> Ingest
```bash
# 1. Resumable scraping into data/raw/
python scripts/scrape_egyptian_law.py --delay 2.0

# 2. Arabic cleaning, MD5 deduplication, and article-aware chunking into data/processed/
python scripts/clean_and_chunk.py --raw-dir data/raw --output-dir data/processed

# 3. Batch embed ("passage: ") and upsert into Qdrant (egyptian_law_public)
python scripts/ingest.py --input-dir data/processed --batch-size 64
```

### Option B: Quick Offline Sample Pipeline Test
```bash
python scripts/scrape_egyptian_law.py --seed-sample
python scripts/clean_and_chunk.py
python scripts/ingest.py
```

---

## API Reference

### `GET /health`
Returns service health and connectivity for `qdrant`, `llama_server`, and `redis`.

### `POST /api/v1/company/{company_id}/documents`
Upload a private company `.pdf`, `.docx`, or `.txt` file into the tenant-isolated `company_private_cases` collection:
```bash
curl -X POST "http://localhost:8000/api/v1/company/acme-eg/documents" \
  -F "file=@contract.pdf" \
  -F "doc_title=Supply Contract 2026" \
  -F "doc_type=contract"
```

### `POST /api/v1/chat` (SSE Streaming)
```bash
curl -N -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "فصلوني من الشغل بدون سبب، أعمل إيه بالظبط؟",
    "mode": "auto"
  }'
```

**SSE Event Sequence:**
1. `event: metadata` — `{mode, in_scope, from_cache, used_web_search, company_id, citation_count}`
2. `event: citations` — `{citations: [...]}` (delivered immediately before LLM generation)
3. `event: token` — `{delta: "..."}` (streamed token-by-token)
4. `event: done` — `{finish_reason: "stop" | "out_of_scope" | "cache_hit" | "error"}`

---

## Running Tests Locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

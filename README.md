# MostasharQ (مستشارَك)

A modular, **CPU-first** AI legal assistant for **Egyptian Law**, built for **zero paid LLM API cost**, **strict multi-tenant company document privacy**, and **grounded, verifiable Arabic responses** in both **Modern Standard Legal Arabic** and **Egyptian colloquial Arabic**.

---

## Key Capabilities

- **CPU-First Local LLM (`llama-server`)**: Runs quantized **Gemma 3 4B (`Q4_K_M`, ~2.5 GB)** locally over an OpenAI-compatible `/v1/chat/completions` API with Flash Attention, `q8_0` KV-cache quantization, automatic `system`-role folding, and `cache_prompt: true`.
- **Two Switchable Knowledge Modes (`ENABLE_RAG`)**:
  - **Direct Web Search Mode (`ENABLE_RAG=false`)** — Searches trusted Egyptian legal sources via **Serper.dev (Google Egypt, `gl=eg&hl=ar`)** with automatic **Top-1 article paragraph extraction**, social media spam filtering, and free `ddgs` fallback.
  - **Hybrid Legal RAG Mode (`ENABLE_RAG=true`)** — Retrieves from **3,700 clean, deduplicated chunks** (Egyptian Constitution, 20 statutes, Court of Cassation & Supreme Constitutional Court rulings) stored in **Qdrant** (`intfloat/multilingual-e5-small`, 384-dim) with exact article lookup and hybrid lexical + semantic reranking.
- **Deterministic Legal Harness & Grounding Audit**: Parses user intent, normalizes Arabic-Indic digits, expands Egyptian colloquial phrasing into formal statutory terms, splits compound queries (*"عقوبة السرقة والقتل العمد"*), rejects ungrounded claims, and emits an SSE `event: verification` audit after generation (supporting both Arabic `مادة N` and English `Article N` in uploaded contracts).
- **Privacy-First Multi-Tenant Document Isolation**: Company uploads (`PDF`, `DOCX`, `TXT`, with optional **Tesseract OCR fallback** for scanned PDFs) are strictly isolated per `company_id` in Qdrant. Private queries automatically disable web search and bypass Redis caching.
- **Smart Conversational Routing**: Greetings, thanks (Egyptian & MSA), identity, and meta/discussion queries respond directly with **zero forced citations and zero unnecessary search calls**.
- **Optional Production Security**: Built-in `X-API-Key` authentication and per-IP sliding-window rate limiting middleware for public deployments.

---

## Architecture

```mermaid
flowchart TD
    U["User Query (AR / Egyptian Colloquial)"] --> R["Pre-LLM Router & Scope Guardrail"]
    R -->|"Greeting / Thanks / Identity / OOS"| D["Instant Direct Reply (0 citations, <10ms)"]
    R -->|"Legal / Discussion"| P["Input Understanding Layer<br/>(intent, laws, article numbers, compound split)"]
    P --> C{"Public Single-Turn?<br/>Redis Cache Hit"}
    C -->|"Hit"| S["SSE Stream"]
    C -->|"Miss"| M{"Knowledge Source"}
    M -->|"ENABLE_RAG=true"| Q["Qdrant Hybrid RAG<br/>(egyptian_law_public + private company_id)"]
    M -->|"ENABLE_RAG=false"| W["Serper.dev Google Egypt + Top-1 Reader<br/>(with ddgs fallback)"]
    Q -->|"Low confidence (<0.86)"| W
    Q --> H["Grounding Harness<br/>(dedup, rank, authority labels)"]
    W --> H
    H --> L["llama-server (Gemma 3 4B Q4_K_M)"]
    L --> A["Post-Generation Grounding Audit<br/>(Arabic ماده N + English Article N)"]
    A --> S
```

---

## Model Options, Fine-Tuning & Switching

MostasharQ keeps model selection completely decoupled via `LLM_MODEL_NAME` in `.env`, so you can switch between **base**, **fine-tuned**, **legacy**, and **GPU 16-bit** models in seconds.

### Available Models

| Option | Model / Repository | Size | Best For |
|---|---|---:|---|
| **A. Base Gemma 3 4B (Recommended)** | [`unsloth/gemma-3-4b-it-GGUF`](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF) (`gemma-3-4b-it-Q4_K_M.gguf`) | **2.49 GB** | **Best overall synthesis**, natural Arabic & Egyptian tone, zero synthetic boilerplate |
| **B. Fine-Tuned Gemma 3 4B (GGUF / LoRA)** | [`theg4br/MostasharQ-Gemma3-4B-Egyptian-Law-GGUF`](https://huggingface.co/theg4br/MostasharQ-Gemma3-4B-Egyptian-Law-GGUF) (`Q4_K_M`, `Q8_0`, `lora_adapter/`) | **2.49 GB / 4.13 GB** | Grounded statutory extraction & strict anti-hallucination experiments |
| **C. Fine-Tuned Gemma 3 4B (16-bit GPU)** | [`theg4br/MostasharQ-Gemma3-4B-Egyptian-Law`](https://huggingface.co/theg4br/MostasharQ-Gemma3-4B-Egyptian-Law) | **8.60 GB** | `vLLM`, `Transformers`, or GPU servers without quantization loss |
| **D. Legacy Qwen2.5-3B (GGUF)** | [`theg4br/MostasharQ-Qwen2.5-3B-Egyptian-Law-GGUF`](https://huggingface.co/theg4br/MostasharQ-Qwen2.5-3B-Egyptian-Law-GGUF) (`Qwen2.5-3B-Instruct.Q4_K_M.gguf`) | **1.93 GB** | Tighter RAM/CPU environments |

### How to Switch Models

```bash
# 1. Download your chosen GGUF into ./models
hf download unsloth/gemma-3-4b-it-GGUF gemma-3-4b-it-Q4_K_M.gguf --local-dir models
# Or fine-tuned Gemma 3 4B:
# hf download theg4br/MostasharQ-Gemma3-4B-Egyptian-Law-GGUF Gemma3-4B-It.Q4_K_M.gguf --local-dir models
# Or legacy Qwen2.5-3B:
# hf download theg4br/MostasharQ-Qwen2.5-3B-Egyptian-Law-GGUF Qwen2.5-3B-Instruct.Q4_K_M.gguf --local-dir models

# 2. Point .env to the filename
sed -i 's/^LLM_MODEL_NAME=.*/LLM_MODEL_NAME=gemma-3-4b-it-Q4_K_M.gguf/' .env

# 3. Restart llama-server and API
docker compose up -d llama-server api
```

> **Note:** `LLMClientService` automatically folds the `system` prompt into the first `user` turn whenever `"gemma"` is in `LLM_MODEL_NAME`, and preserves standard `system` role messages for Qwen or other ChatML models.

### Fine-Tuning Dataset & Honest Lessons Learned

We built and published a **source-grouped, 12-category SFT dataset** grounded in Egyptian legislation and rulings:

- **Dataset:** [`theg4br/mostasharq-egyptian-law-chatml`](https://huggingface.co/datasets/theg4br/mostasharq-egyptian-law-chatml) — **2,562 examples** (`train`: 2,306 / `validation`: 256) covering formal MSA explanations, Egyptian colloquial explanations, penalty extraction, exceptions, deadlines/numbers, multi-doc distractors, multi-doc synthesis, multi-turn follow-ups, court rulings, law overviews, anti-hallucination traps, and identity/OOS refusals.
- **What we observed in real testing:**
  1. **Fine-tuned Gemma 3 4B clearly beat fine-tuned Qwen2.5-3B** on Arabic fluency, penalty extraction (`10/10`), false-premise rejection (`10/10`), and partial-evidence honesty (`10/10`).
  2. **However, on open-ended multi-source web synthesis**, the **base `gemma-3-4b-it`** significantly outperformed our LoRA checkpoint — because synthetic training templates caused the fine-tuned LoRA to copy-paste bullet lines instead of flexibly synthesizing 6 search results.
  3. **Takeaway:** Use **base `gemma-3-4b-it`** for natural, flexible synthesis today; keep the LoRA adapter and 16-bit repo as a foundation for a future Round-2 fine-tune with human/high-capacity-LLM multi-source examples.

---

## Tech Stack & Why We Chose It

| Layer | Technology | Why |
|---|---|---|
| **API & Streaming** | **FastAPI** + async SSE (`uvicorn`) | Native async streaming, strict Pydantic validation, auto OpenAPI docs, minimal overhead |
| **Local LLM Runtime** | **`llama.cpp` (`llama-server`)** | Best CPU inference performance on commodity Linux hosts, OpenAI-compatible API, `q8_0` KV-cache, Flash Attention, prompt caching |
| **Default LLM** | **Gemma 3 4B (`Q4_K_M`)** | Strong multilingual/Arabic reasoning and natural Egyptian phrasing inside a ~2.5 GB RAM footprint |
| **Vector Store** | **Qdrant** | Fast payload-filtered multi-tenant isolation (`company_id`), clean REST/gRPC APIs, easy Docker deployment |
| **Embeddings** | **`intfloat/multilingual-e5-small`** (384-dim) | Strong Arabic semantic retrieval at tiny CPU memory & latency cost |
| **Web Search** | **Serper.dev** (Google Egypt) + **`ddgs`** fallback | Fast (`<1s`), reliable `gl=eg&hl=ar` search results with `answerBox` support and automatic zero-key fallback |
| **Caching** | **Redis 7 (Alpine)** | Instant repeat responses for public queries; strictly bypassed for private `company_id` requests |
| **Document Parsing** | **`pypdf`**, **`python-docx`**, optional **Tesseract OCR** | Handles contracts/memos across PDF/DOCX/TXT with lazy `ara+eng` OCR fallback for scanned PDFs |
| **Scraping & Cleaning** | **`httpx`**, **`BeautifulSoup4`**, `lxml` | Resumable snapshots, HTML noise stripping, word-boundary chunking, MD5 Arabic deduplication |
| **Testing** | **`pytest`** + `pytest-asyncio` | Fast isolated unit/integration tests covering routing, RAG isolation, harness, parser, security, and SSE |

---

## Project Structure

```text
mostasharq/
├── app/
│   ├── api/
│   │   ├── routes_chat.py          # POST /api/v1/chat (SSE streaming)
│   │   ├── routes_documents.py     # POST/GET/DELETE /api/v1/company/{company_id}/documents
│   │   ├── routes_health.py        # GET /health
│   │   └── routes_ui.py            # GET / (local RTL Arabic UI if present)
│   ├── core/
│   │   ├── config.py               # Typed Pydantic settings & system prompts
│   │   ├── schemas.py              # Request/response/citation models
│   │   └── security.py             # Optional X-API-Key auth & per-IP rate limiting
│   ├── orchestrator/
│   │   └── chat_pipeline.py        # Full SSE orchestration pipeline
│   ├── services/
│   │   ├── cache.py                # Public-only Redis cache
│   │   ├── document_parser.py      # PDF/DOCX/TXT extraction, Arabic cleaning, OCR hook
│   │   ├── embeddings.py           # multilingual-e5-small wrapper
│   │   ├── harness.py              # Query expansion, reranking, grounding audit
│   │   ├── input_parser.py         # Intent, laws, article numbers, compound splitting
│   │   ├── llm_client.py           # Async llama-server streaming client (Gemma 3 aware)
│   │   ├── router.py               # Scope guardrail, greetings/thanks, dialect mode router
│   │   ├── vector_store.py         # Multi-tenant Qdrant store & hybrid reranker
│   │   └── web_search.py           # Serper.dev Google Egypt + Top-1 reader + ddgs fallback
│   └── main.py                     # FastAPI application factory & lifespan warmup
├── scripts/
│   ├── scrape_egyptian_law.py      # Resumable scraper (Constitution, 20 statutes, rulings)
│   ├── clean_and_chunk.py          # Normalization, MD5 dedup, article-aware chunking
│   ├── ingest.py                   # Batch embed & upsert into Qdrant
│   ├── build_finetune_dataset.py   # Source-grouped 12-category SFT JSONL generator
│   └── eval_benchmark.py           # Automated live evaluation benchmark
├── tests/                          # 43 pytest unit & integration tests
├── docs/                           # Phase & feature documentation
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Hardware Requirements

| Profile | CPU | RAM | Disk | Notes |
|---|---|---|---|---|
| **Minimum (CPU-only, `Q4_K_M`)** | 4 physical cores (x86_64 AVX2 or ARM64) | **8 GB** | **10 GB** free | Works comfortably for single-user testing (~30–90s per long answer depending on CPU) |
| **Preferred (CPU-only, `Q4_K_M`)** | **8+ physical cores** (modern Ryzen/Intel/Apple Silicon) | **16 GB+** | **20 GB** free | Smooth concurrent Qdrant + Redis + `multilingual-e5-small` + `llama-server` |
| **Optional GPU (`Q8_0` / 16-bit `vLLM`)** | 4+ cores | **16 GB+** RAM | **30 GB** free | **8–12 GB VRAM** for full 16-bit `vLLM` inference (~1–2s per answer) |

---

## Quick Start & Deployment

### 1. Clone & Configure Environment

```bash
git clone https://github.com/theg4br/mostasharq.git
cd mostasharq
cp .env.example .env
```

Key `.env` variables:

```env
# Model (downloaded into ./models/)
LLM_MODEL_NAME=gemma-3-4b-it-Q4_K_M.gguf
LLAMA_THREADS=8

# Knowledge mode: false = Serper/Web Search Overview, true = Qdrant Legal RAG + Web Fallback
ENABLE_RAG=false
WEB_SEARCH_MAX_RESULTS=6
SERPER_API_KEY=your_serper_key_here   # Free tier: https://serper.dev (optional; falls back to ddgs)

# Optional production protection (leave API_KEY empty for open local dev)
API_KEY=
RATE_LIMIT_PER_MINUTE=60
```

### 2. Download the GGUF Model

```bash
mkdir -p models
hf download unsloth/gemma-3-4b-it-GGUF gemma-3-4b-it-Q4_K_M.gguf --local-dir models
```

### 3. Start the Stack with Docker Compose

```bash
docker compose up -d --build
curl http://localhost:8000/health
```

*(If you override `API_HOST_PORT` in `.env`, e.g. `8005`, use `http://localhost:8005`.)*

### 4. (Optional) Populate the Egyptian Law Qdrant Index (`ENABLE_RAG=true`)

```bash
# Scrape raw legal snapshots -> clean & deduplicate -> ingest into Qdrant
python scripts/scrape_egyptian_law.py --delay 1.5
python scripts/clean_and_chunk.py --raw-dir data/raw --output-dir data/processed
docker compose exec api python scripts/ingest.py --input-dir /app/data/processed --batch-size 64
```

### 5. Optional Scanned-PDF OCR Support

To extract text from image-based/scanned Arabic & English PDFs, install `tesseract-ocr`, `tesseract-ocr-ara`, `poppler-utils`, and `pip install pytesseract pdf2image`. The parser invokes OCR automatically whenever `pypdf` extracts empty text.

### 6. Production Deployment Notes

- Set a strong `API_KEY` in `.env` (clients send `X-API-Key: <key>` on `/api/*` requests; `/health` remains exempt for load balancers).
- Tune `RATE_LIMIT_PER_MINUTE` to protect `SERPER_API_KEY` quota and CPU capacity.
- Put **Caddy** or **Nginx** in front of FastAPI with TLS and disable response buffering (`proxy_buffering off;`) for smooth SSE streaming.
- Never commit `.env`, API keys, or model weights.

---

## API Reference

### `GET /health`
Returns connectivity status for `qdrant`, `llama_server`, and `redis`.

### `POST /api/v1/chat` (SSE Streaming)

```bash
curl -N -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "ما هي عقوبة السرقة في القانون المصري؟",
    "mode": "auto",
    "allow_web_search": true,
    "max_tokens": 1024
  }'
```

**SSE Event Sequence:**
1. `event: metadata` — `{mode, in_scope, from_cache, used_web_search, company_id, citation_count}`
2. `event: citations` — `{citations: [...]}` (delivered before generation begins)
3. `event: token` — `{delta: "..."}` (streamed token-by-token)
4. `event: verification` — `{grounded, cited_articles, verified_articles, unverified_articles, warning_note}`
5. `event: done` — `{finish_reason: "stop" | "out_of_scope" | "no_evidence" | "cache_hit" | "error"}`

### Company Documents (Tenant-Isolated)

```bash
# Upload (PDF / DOCX / TXT)
curl -X POST "http://localhost:8000/api/v1/company/acme-eg/documents" \
  -F "file=@contract.pdf" \
  -F "doc_title=Supply Contract 2026" \
  -F "doc_type=contract"

# List indexed documents
curl "http://localhost:8000/api/v1/company/acme-eg/documents"

# Delete a document and all its chunks
curl -X DELETE "http://localhost:8000/api/v1/company/acme-eg/documents/Supply%20Contract%202026"
```

---

## Testing & Evaluation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit & integration tests (43 tests)
pytest -v

# Run automated live benchmark against a running server
python scripts/eval_benchmark.py --base-url http://localhost:8000
```

---

## Legal Disclaimer

MostasharQ is an **AI legal research assistant**, not a licensed attorney and not a substitute for formal legal advice or representation. Egyptian legislation is amended periodically; always verify cited articles and rulings against official publications.

## License

Licensed under the [Apache License 2.0](LICENSE).

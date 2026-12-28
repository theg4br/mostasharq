# Automated Egyptian Legal RAG Data Pipeline

## Stage 1: Resumable Scraping (`scripts/scrape_egyptian_law.py`)
- Fetches publicly accessible Egyptian legal sources (Constitution, Civil/Labor/Penal/Personal Status statutes, and public Court of Cassation principles) with polite delays, retries, and a descriptive `User-Agent`.
- Saves raw HTML/JSON snapshots under `data/raw/` along with `source_url` and `fetched_at` so runs are resumable.
- Includes `--seed-sample` for offline local testing of the end-to-end pipeline.

## Stage 2: Cleaning, Deduplication & Legal-Aware Chunking (`scripts/clean_and_chunk.py`)
- Strips HTML boilerplate (`script`, `style`, `nav`, `header`, `footer`, `aside`, ads).
- Cleans Arabic text: removes tatweel (`ـ`), control chars, and excessive whitespace while preserving readable Arabic orthography and legal punctuation; normalizes Arabic-Indic digits (`٠-٩` -> `0-9`).
- Deduplicates using MD5 over normalized text so repeated articles or rulings are dropped.
- **Legal-Aware Chunking**:
  - Constitution & Statutes: splits by article (`مادة` / `المادة`) first so articles are never cut in half across chunks; prepends `[law_name | chapter | مادة X]` to chunk text and metadata.
  - Long articles (>750 chars) & Public Cases: sub-chunks at ~700 chars with ~110 char overlap, preserving all parent metadata.
- Outputs `data/processed/constitution.jsonl`, `statutes.jsonl`, and `public_cases.jsonl`.

## Stage 3: Batch Qdrant Ingestion (`scripts/ingest.py`)
- Streams JSONL files from `data/processed/`, embeds in batches with `"passage: "`, and upserts idempotently into `egyptian_law_public`.

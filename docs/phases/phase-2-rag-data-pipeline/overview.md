# Phase 2: RAG Storage, Document Parsing & Data Pipeline

## Objective
Implement the CPU-first embedding layer (`intfloat/multilingual-e5-small`), multi-tenant Qdrant vector store (`egyptian_law_public` and tenant-isolated `company_private_cases`), private document ingestion API (`POST /api/v1/company/{company_id}/documents`), and the three-stage automated Egyptian legal data pipeline (`scrape_egyptian_law.py`, `clean_and_chunk.py`, `ingest.py`).

## Scope
- `app/services/embeddings.py`: Lazy-loaded E5 wrapper enforcing `"passage: "` and `"query: "` prefixes.
- `app/services/vector_store.py`: Dual Cosine (384-dim) Qdrant collections with strict `company_id` payload filtering and deterministic idempotent upserts.
- `app/services/document_parser.py`: PDF/DOCX/TXT extraction, Arabic cleanup, and boundary-aware overlapping chunking.
- `app/api/routes_documents.py`: Multipart upload endpoint indexing private company documents.
- `scripts/`: Resumable scraper, legal-aware cleaner/chunker with MD5 deduplication, and batch Qdrant indexer.

## Exit Criteria
- Tenant isolation verified: queries for company A never return chunks belonging to company B.
- Legal-aware chunker preserves complete articles (`مادة`) without mid-article splitting and sub-chunks only when items exceed ~600–800 characters.
- All Phase 2 unit and integration tests pass with in-memory Qdrant.

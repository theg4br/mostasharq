# Vector Store, Embeddings & Private Document Ingestion

## Embeddings (`app/services/embeddings.py`)
- Model: `intfloat/multilingual-e5-small` (384 dimensions, normalized vectors for Cosine similarity).
- Enforces E5 asymmetric prefixes: `"query: "` for retrieval queries and `"passage: "` for indexed chunks.
- Lazy-initializes `SentenceTransformer` on CPU so app startup and unit tests remain fast.

## Multi-Tenant Qdrant Store (`app/services/vector_store.py`)
- **`egyptian_law_public`**: stores `constitution`, `statute`, and `public_case` records (`top_k=3`).
- **`company_private_cases`**: stores `private_case` records (`top_k=2`) with mandatory `company_id`, `doc_title`, `doc_type`, and `chunk_index` metadata.
- Every private search applies an explicit Qdrant `Filter` on `company_id` and rejects empty tenant identifiers.
- Deterministic UUIDv5 point IDs guarantee idempotent re-ingestion without duplicate points.

## Document Upload API (`POST /api/v1/company/{company_id}/documents`)
- Accepts `.pdf`, `.docx`, and `.txt` files via `multipart/form-data`.
- Extracts text, cleans Arabic noise, splits into overlapping chunks (~750 chars, ~120 overlap), embeds with `"passage: "`, and upserts into `company_private_cases`.

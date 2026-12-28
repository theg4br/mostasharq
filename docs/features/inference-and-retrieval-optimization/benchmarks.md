# Inference & Retrieval Optimization Benchmarks

## Summary of Improvements
1. **Startup Embedding Pre-Warming (`PRELOAD_EMBEDDING_MODEL=true`)**:
   - Eliminated first-request cold-start delay for `intfloat/multilingual-e5-small`.
   - First-request Time-to-Citations dropped from **9,220 ms** to **133 ms** (~69x faster).
2. **Expanded Egyptian Legal Corpus (`scripts/scrape_egyptian_law.py` + `scripts/clean_and_chunk.py`)**:
   - Fixed MediaWiki HTML container selection (`.mw-parser-output` before noise pruning) so Wikisource statutes are extracted cleanly.
   - Grew live Qdrant `egyptian_law_public` corpus from **1,692** to **3,164** verified chunks covering the Constitution (2019), Labor Law (12/2003 & 14/2025), Social Insurance (148/2019), Civil & Commercial Procedures (13/1968), Personal Status (1/2000), Penal Code (58/1937), Criminal Procedure (150/1950), Civil Service (81/2016), Investment (72/2017), Judicial Authority (46/1972), and public court rulings.
3. **Hybrid Arabic Lexical + Article-Number Reranking (`app/services/vector_store.py`)**:
   - Fetches expanded candidate pool from Qdrant and reranks via `0.75 * dense + 0.25 * arabic_lexical_overlap + 0.15 * exact_article_bonus`.
   - Exact article queries (e.g. Labor Law Article 122) now rank #1 and #2 immediately.
4. **CPU `llama-server` & Context Budget Tuning (`docker-compose.yml`, `app/orchestrator/chat_pipeline.py`)**:
   - Enabled `--cont-batching`, `--slot-prompt-similarity 0.1`, and matched `--threads`/`--threads-batch` to physical cores (`8`, avoiding SMT contention).
   - Tightened LLM prompt context budget to `1900` chars (`650` chars max per citation) while still streaming full verbatim citations to users via SSE.
   - Reduced prompt tokens from **~1,268** to **~784 tokens**, total response latency from **43.3s** to **28.0s**, and sustained **13.8 tok/s** on CPU (`7.2 ms` on Redis cache hits).

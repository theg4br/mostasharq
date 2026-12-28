#!/usr/bin/env python3
"""Batch indexer for processed Egyptian legal JSONL files into Qdrant.

Reads `data/processed/*.jsonl`, embeds texts using `intfloat/multilingual-e5-small`
with the `"passage: "` prefix, and upserts idempotently into `egyptian_law_public`.

Usage:
    python scripts/ingest.py --input-dir data/processed --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.services.embeddings import E5EmbeddingService, EmbeddingProvider  # noqa: E402
from app.services.vector_store import VectorStoreService  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ingest")


def load_jsonl_records(input_dir: Path) -> List[Dict[str, Any]]:
    """Read all JSONL records from input_dir."""
    records: List[Dict[str, Any]] = []
    for jsonl_path in sorted(input_dir.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                    if rec.get("text"):
                        records.append(rec)
                except json.JSONDecodeError as exc:
                    logger.warning("Invalid JSON in %s:%d: %s", jsonl_path, line_no, exc)
    return records


def ingest_directory(
    input_dir: Path,
    vector_store: VectorStoreService,
    batch_size: int = 64,
) -> int:
    """Load JSONL files from input_dir and upsert into Qdrant public collection."""
    records = load_jsonl_records(input_dir)
    if not records:
        logger.warning("No records found in %s", input_dir)
        return 0

    total = vector_store.upsert_public_records(records, batch_size=batch_size)
    logger.info("Ingested %d public Egyptian legal chunks into Qdrant.", total)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest processed legal JSONL into Qdrant.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--qdrant-url", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    embedder: EmbeddingProvider = E5EmbeddingService(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    vector_store = VectorStoreService(
        embedding_service=embedder,
        qdrant_url=args.qdrant_url or settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        public_collection=settings.qdrant_public_collection,
        private_collection=settings.qdrant_private_collection,
    )
    ingest_directory(args.input_dir, vector_store=vector_store, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

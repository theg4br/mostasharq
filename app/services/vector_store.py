"""Multi-tenant Qdrant vector store for public Egyptian law and private company docs."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.schemas import Citation, SourceType
from app.services.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)

UUID_NAMESPACE = uuid.UUID("8f5c7a24-6d44-4c62-9f4e-9810c54d11a1")


def _deterministic_id(key: str) -> str:
    return str(uuid.uuid5(UUID_NAMESPACE, key))


def _format_citation_title(source_type: SourceType, metadata: Dict[str, Any]) -> str:
    if source_type == SourceType.CONSTITUTION:
        law = metadata.get("law_name") or "الدستور المصري"
        article = metadata.get("article_number")
        return f"{law} - مادة {article}" if article else law

    if source_type == SourceType.STATUTE:
        law = metadata.get("law_name") or "قانون مصري"
        law_num = metadata.get("law_number")
        article = metadata.get("article_number")
        parts = [law]
        if law_num:
            parts.append(f"رقم {law_num}")
        if article:
            parts.append(f"مادة {article}")
        return " - ".join(parts)

    if source_type == SourceType.PUBLIC_CASE:
        court = metadata.get("court_name") or "محكمة النقض"
        case_num = metadata.get("case_number")
        year = metadata.get("year")
        parts = [court]
        if case_num:
            parts.append(f"طعن رقم {case_num}")
        if year:
            parts.append(f"لسنة {year}")
        return " - ".join(parts)

    if source_type == SourceType.PRIVATE_CASE:
        title = metadata.get("doc_title") or "مستند شركة خاص"
        doc_type = metadata.get("doc_type")
        chunk_idx = metadata.get("chunk_index")
        suffix = f" ({doc_type})" if doc_type else ""
        part = f" [جزء {chunk_idx + 1}]" if isinstance(chunk_idx, int) else ""
        return f"{title}{suffix}{part}"

    return str(metadata.get("title") or "مصدر قانوني")


class VectorStoreService:
    """Manages public Egyptian law and tenant-isolated private company collections."""

    def __init__(
        self,
        embedding_service: EmbeddingProvider,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        public_collection: str = "egyptian_law_public",
        private_collection: str = "company_private_cases",
        client: Optional[QdrantClient] = None,
    ) -> None:
        self._embedder = embedding_service
        self._public_collection = public_collection
        self._private_collection = private_collection
        self._dim = embedding_service.dimension

        if client is not None:
            self._client = client
        elif qdrant_url == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            self._client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key or None)

    @property
    def client(self) -> QdrantClient:
        return self._client

    def ensure_collections(self) -> None:
        """Idempotently create both Cosine collections and payload indexes."""
        existing = {c.name for c in self._client.get_collections().collections}

        for collection_name in (self._public_collection, self._private_collection):
            if collection_name not in existing:
                self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=self._dim,
                        distance=qmodels.Distance.COSINE,
                    ),
                )
                logger.info("Created Qdrant collection '%s' (dim=%d)", collection_name, self._dim)

        # Create keyword payload indexes where supported (no-op on in-memory client if unsupported)
        try:
            self._client.create_payload_index(
                collection_name=self._private_collection,
                field_name="company_id",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            self._client.create_payload_index(
                collection_name=self._public_collection,
                field_name="source_type",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            logger.debug("Payload index creation skipped or already present.")

    def upsert_public_records(
        self,
        records: Sequence[Dict[str, Any]],
        batch_size: int = 64,
    ) -> int:
        """Embed and upsert public Egyptian legal records into egyptian_law_public."""
        if not records:
            return 0
        self.ensure_collections()

        total_upserted = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            texts = [str(r["text"]) for r in batch]
            vectors = self._embedder.embed_passages(texts, batch_size=batch_size)

            points: List[qmodels.PointStruct] = []
            for record, vector in zip(batch, vectors):
                source_type = str(record.get("source_type", SourceType.STATUTE.value))
                dedup_key = str(
                    record.get("id")
                    or record.get("content_hash")
                    or f"{source_type}:{record.get('law_name', '')}:{record.get('article_number', '')}:{record['text'][:120]}"
                )
                payload = dict(record)
                payload["source_type"] = source_type
                points.append(
                    qmodels.PointStruct(
                        id=_deterministic_id(dedup_key),
                        vector=vector,
                        payload=payload,
                    )
                )

            self._client.upsert(
                collection_name=self._public_collection,
                points=points,
                wait=True,
            )
            total_upserted += len(points)

        return total_upserted

    def upsert_private_chunks(
        self,
        company_id: str,
        doc_title: str,
        doc_type: str,
        chunks: Sequence[str],
        batch_size: int = 32,
    ) -> int:
        """Embed and upsert tenant-isolated private company document chunks."""
        clean_company_id = (company_id or "").strip()
        if not clean_company_id:
            raise ValueError("company_id is required for private document indexing.")
        if not chunks:
            return 0

        self.ensure_collections()
        vectors = self._embedder.embed_passages(chunks, batch_size=batch_size)

        points: List[qmodels.PointStruct] = []
        for idx, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
            point_key = f"{clean_company_id}:{doc_title}:{doc_type}:{idx}:{chunk_text[:80]}"
            payload = {
                "source_type": SourceType.PRIVATE_CASE.value,
                "company_id": clean_company_id,
                "doc_title": doc_title,
                "doc_type": doc_type,
                "chunk_index": idx,
                "text": chunk_text,
            }
            points.append(
                qmodels.PointStruct(
                    id=_deterministic_id(point_key),
                    vector=vector,
                    payload=payload,
                )
            )

        self._client.upsert(
            collection_name=self._private_collection,
            points=points,
            wait=True,
        )
        return len(points)

    def _points_to_citations(self, points: Sequence[Any]) -> List[Citation]:
        citations: List[Citation] = []
        for pt in points:
            payload = dict(pt.payload or {})
            text = str(payload.pop("text", "")).strip()
            if not text:
                continue
            raw_source_type = payload.get("source_type", SourceType.STATUTE.value)
            try:
                source_type = SourceType(raw_source_type)
            except ValueError:
                source_type = SourceType.STATUTE
            score = max(0.0, float(getattr(pt, "score", 0.0) or 0.0))
            title = _format_citation_title(source_type, payload)
            citations.append(
                Citation(
                    source_type=source_type,
                    title=title,
                    text=text,
                    score=round(score, 4),
                    metadata=payload,
                )
            )
        return citations

    def search_public(self, query: str, top_k: int = 3) -> List[Citation]:
        """Search the public Egyptian law collection."""
        self.ensure_collections()
        query_vector = self._embedder.embed_query(query)
        response = self._client.query_points(
            collection_name=self._public_collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        return self._points_to_citations(response.points)

    def search_private(
        self,
        query: str,
        company_id: str,
        top_k: int = 2,
    ) -> List[Citation]:
        """Search private company documents with mandatory strict company_id isolation."""
        clean_company_id = (company_id or "").strip()
        if not clean_company_id:
            raise ValueError("company_id is required to search private company documents.")

        self.ensure_collections()
        query_vector = self._embedder.embed_query(query)
        tenant_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="company_id",
                    match=qmodels.MatchValue(value=clean_company_id),
                )
            ]
        )
        response = self._client.query_points(
            collection_name=self._private_collection,
            query=query_vector,
            query_filter=tenant_filter,
            limit=top_k,
            with_payload=True,
        )
        return self._points_to_citations(response.points)

    def search_all(
        self,
        query: str,
        company_id: Optional[str] = None,
        public_top_k: int = 3,
        private_top_k: int = 2,
    ) -> Tuple[List[Citation], float]:
        """Search public law and (when company_id is provided) tenant-isolated private docs."""
        citations = self.search_public(query, top_k=public_top_k)
        if company_id:
            citations.extend(
                self.search_private(query, company_id=company_id, top_k=private_top_k)
            )
        citations.sort(key=lambda c: c.score, reverse=True)
        best_score = citations[0].score if citations else 0.0
        return citations, best_score

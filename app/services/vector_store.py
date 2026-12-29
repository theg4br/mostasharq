"""Multi-tenant Qdrant vector store for public Egyptian law and private company docs."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.schemas import Citation, SourceType
from app.services.document_parser import normalize_for_dedup
from app.services.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)

UUID_NAMESPACE = uuid.UUID("8f5c7a24-6d44-4c62-9f4e-9810c54d11a1")

ARABIC_STOPWORDS = {
    "في", "من", "الي", "على", "علي", "عن", "مع", "ما", "هو", "هي", "هم",
    "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "او", "و", "ان",
    "كان", "يكون", "لا", "لم", "لن", "قد", "كل", "بعد", "قبل", "عند",
    "بين", "حتي", "اذا", "لو", "ايه", "ازاي", "عشان", "بالظبط", "فيها",
    # Conversational Egyptian/MSA filler words
    "عايز", "عايزه", "عاوز", "اعرف", "قولي", "ممكن", "محتاج", "محتاجه", "اريد",
    # Corpus-wide legal boilerplate words present in almost every chunk
    "قانون", "القانون", "المصري", "المصريه", "مصر", "ماده", "الماده",
    "رقم", "لسنه", "احكام", "بشان", "حكم", "عقوبه", "عقوبات",
}
QUERY_ARTICLE_RE = re.compile(r"(?:ال)?ماده\s*\(?\s*(\d+)\s*\)?")


def _tokenize_arabic(text: str) -> Set[str]:
    norm = normalize_for_dedup(text)
    raw_tokens = re.findall(r"[\w\u0600-\u06FF]{2,}", norm)
    tokens: Set[str] = set()
    for tok in raw_tokens:
        if tok in ARABIC_STOPWORDS:
            continue
        # Strip common Arabic clitic + definite article prefixes ("وال", "بال", "كال", "فال", "لل", "ال")
        stem = tok
        for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
            if stem.startswith(prefix) and len(stem) > len(prefix) + 2:
                stem = stem[len(prefix) :]
                break
        # Normalize feminine taa-marbuta (normalized to "ه") so "مشدده" matches "مشدد" and "سرقه" matches "سرق"
        if stem.endswith("ه") and len(stem) > 3:
            stem = stem[:-1]
        if stem not in ARABIC_STOPWORDS:
            tokens.add(stem)
    return tokens


def _hybrid_rerank(query: str, citations: List[Citation], top_k: int) -> List[Citation]:
    """Rerank dense Qdrant candidates using Arabic lexical coverage, low-overlap penalty, and exact article match."""
    if len(citations) <= 1:
        return citations[:top_k]

    core_query = query.split("—")[0].strip() or query
    q_tokens = _tokenize_arabic(query)
    q_norm = normalize_for_dedup(core_query)
    q_articles = set(QUERY_ARTICLE_RE.findall(q_norm))

    scored: List[Tuple[float, Citation]] = []
    for cit in citations:
        dense_score = cit.score
        if q_tokens:
            doc_tokens = _tokenize_arabic(f"{cit.title} {cit.text}")
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
        else:
            overlap = 0.0

        article_bonus = 0.0
        cit_art = str(cit.metadata.get("article_number") or "").strip()
        if q_articles and cit_art and any(a == cit_art.split()[0] for a in q_articles):
            article_bonus = 0.15

        # Penalize candidates that miss almost all core query terms so unrelated high-dense hits don't win
        low_overlap_penalty = -0.06 if (len(q_tokens) >= 2 and overlap < 0.15) else 0.0

        calibrated_dense = max(0.0, (dense_score - 0.35) / 0.65) if dense_score > 0.35 else dense_score
        blended = max(
            0.0,
            min(1.0, round(calibrated_dense + 0.22 * overlap + article_bonus + low_overlap_penalty, 4)),
        )
        scored.append((blended, cit.model_copy(update={"score": blended})))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [cit for _, cit in scored[:top_k]]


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
            self._client.create_payload_index(
                collection_name=self._public_collection,
                field_name="article_number",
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

    def _lookup_exact_articles(self, query: str, limit: int = 4) -> List[Citation]:
        """Directly fetch exact article_number matches from Qdrant when the query cites specific articles."""
        q_norm = normalize_for_dedup(query)
        articles = list(dict.fromkeys(QUERY_ARTICLE_RE.findall(q_norm)))[:3]
        if not articles:
            return []

        q_tokens = _tokenize_arabic(query)
        exact_hits: List[Citation] = []
        for art in articles:
            art_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="article_number",
                        match=qmodels.MatchValue(value=art),
                    )
                ]
            )
            try:
                # Scroll enough candidates across all Egyptian laws sharing the same article number
                points, _ = self._client.scroll(
                    collection_name=self._public_collection,
                    scroll_filter=art_filter,
                    limit=max(limit * 8, 32),
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception:
                continue

            for cit in self._points_to_citations(points):
                title_tokens = _tokenize_arabic(cit.title)
                doc_tokens = _tokenize_arabic(f"{cit.title} {cit.text}")
                title_overlap = (
                    len(q_tokens & title_tokens) / max(len(q_tokens), 1)
                ) if q_tokens else 0.0
                doc_overlap = (
                    len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
                ) if q_tokens else 0.0
                # Strongly favor matching law name + article over unrelated laws with the same article number
                score = min(1.0, round(0.76 + 0.16 * title_overlap + 0.08 * doc_overlap, 4))
                exact_hits.append(cit.model_copy(update={"score": score}))

        exact_hits.sort(key=lambda c: c.score, reverse=True)
        return exact_hits[:limit]

    def search_public(self, query: str, top_k: int = 3) -> List[Citation]:
        """Search public Egyptian law with exact article lookup + hybrid reranking + court precedents."""
        self.ensure_collections()
        # Only run exact-article scroll for articles explicitly cited by the user (before expansion suffix)
        user_query_part = query.split("—")[0].strip() or query
        exact_articles = self._lookup_exact_articles(user_query_part, limit=max(top_k, 3))

        query_vector = self._embedder.embed_query(query)
        candidate_limit = max(top_k * 8, 24)
        response = self._client.query_points(
            collection_name=self._public_collection,
            query=query_vector,
            limit=candidate_limit,
            with_payload=True,
        )
        candidates = self._points_to_citations(response.points)
        dense_results = _hybrid_rerank(query, candidates, top_k=top_k)

        # Merge exact article hits ahead of dense results without duplicates
        merged: List[Citation] = []
        seen_keys: Set[str] = set()
        for cit in [*exact_articles, *dense_results]:
            key = f"{cit.title}:{cit.text[:80]}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(cit)
        top_results = merged[:top_k]

        # Also query real Egyptian court rulings (public_case) so precedents are cited when relevant
        if not any(c.source_type == SourceType.PUBLIC_CASE for c in top_results):
            case_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="source_type",
                        match=qmodels.MatchValue(value=SourceType.PUBLIC_CASE.value),
                    )
                ]
            )
            case_resp = self._client.query_points(
                collection_name=self._public_collection,
                query=query_vector,
                query_filter=case_filter,
                limit=4,
                with_payload=True,
            )
            case_candidates = self._points_to_citations(case_resp.points)
            ranked_cases = _hybrid_rerank(query, case_candidates, top_k=1)
            if ranked_cases and ranked_cases[0].score >= 0.65:
                top_results.append(ranked_cases[0])

        return top_results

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
        candidate_limit = max(top_k * 3, 6)
        response = self._client.query_points(
            collection_name=self._private_collection,
            query=query_vector,
            query_filter=tenant_filter,
            limit=candidate_limit,
            with_payload=True,
        )
        candidates = self._points_to_citations(response.points)
        return _hybrid_rerank(query, candidates, top_k=top_k)

    def search_all(
        self,
        query: str,
        company_id: Optional[str] = None,
        public_top_k: int = 3,
        private_top_k: int = 2,
    ) -> Tuple[List[Citation], float]:
        """Search public law and (when company_id is provided) tenant-isolated private docs."""
        citations: List[Citation] = []
        if public_top_k > 0:
            citations.extend(self.search_public(query, top_k=public_top_k))
        if company_id and private_top_k > 0:
            citations.extend(
                self.search_private(query, company_id=company_id, top_k=private_top_k)
            )
        citations.sort(key=lambda c: c.score, reverse=True)
        best_score = citations[0].score if citations else 0.0
        return citations, best_score

    def list_private_documents(self, company_id: str, limit: int = 500) -> List[Dict[str, Any]]:
        """List distinct indexed documents for a single tenant (strictly filtered by company_id)."""
        clean_company_id = (company_id or "").strip()
        if not clean_company_id:
            return []
        self.ensure_collections()
        tenant_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="company_id",
                    match=qmodels.MatchValue(value=clean_company_id),
                )
            ]
        )
        points, _ = self._client.scroll(
            collection_name=self._private_collection,
            scroll_filter=tenant_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        docs: Dict[str, Dict[str, Any]] = {}
        for pt in points:
            payload = pt.payload or {}
            title = str(payload.get("doc_title") or "مستند").strip()
            entry = docs.setdefault(
                title,
                {
                    "doc_title": title,
                    "doc_type": str(payload.get("doc_type") or "contract"),
                    "chunks_count": 0,
                },
            )
            entry["chunks_count"] += 1
        return sorted(docs.values(), key=lambda d: d["doc_title"])

    def delete_private_document(self, company_id: str, doc_title: str) -> int:
        """Delete all chunks belonging to one tenant's document; returns deleted chunk estimate."""
        clean_company_id = (company_id or "").strip()
        clean_title = (doc_title or "").strip()
        if not clean_company_id or not clean_title:
            return 0
        self.ensure_collections()
        doc_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="company_id",
                    match=qmodels.MatchValue(value=clean_company_id),
                ),
                qmodels.FieldCondition(
                    key="doc_title",
                    match=qmodels.MatchValue(value=clean_title),
                ),
            ]
        )
        points, _ = self._client.scroll(
            collection_name=self._private_collection,
            scroll_filter=doc_filter,
            limit=500,
            with_payload=False,
            with_vectors=False,
        )
        count = len(points)
        if count > 0:
            self._client.delete(
                collection_name=self._private_collection,
                points_selector=qmodels.FilterSelector(filter=doc_filter),
                wait=True,
            )
        return count

"""Phase 2 tests: Arabic cleaning, legal-aware chunking, Qdrant tenant isolation, and upload API."""

from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.main import create_app
from app.services.document_parser import (
    DocumentParserService,
    chunk_text_with_overlap,
    clean_arabic_text,
)
from app.services.vector_store import VectorStoreService
from scripts.clean_and_chunk import (
    md5_dedup_hash,
    run_cleaning_pipeline,
    split_by_articles,
    strip_html_noise,
)
from scripts.ingest import ingest_directory
from scripts.scrape_egyptian_law import seed_sample_snapshots
from tests.conftest import FakeEmbeddingService


def test_arabic_cleaning_removes_tatweel_and_normalizes_digits() -> None:
    raw = "المـــادة (١٢٢):   التعويض لا يقل عن   أجر شهرين\u200f\r\n\r\n\r\nعن كل سنة."
    cleaned = clean_arabic_text(raw)
    assert "ـ" not in cleaned
    assert "122" in cleaned
    assert "\u200f" not in cleaned
    assert "\n\n\n" not in cleaned


def test_legal_aware_chunking_never_cuts_short_articles_in_half() -> None:
    text = (
        "مادة 147: العقد شريعة المتعاقدين، فلا يجوز نقضه ولا تعديله إلا باتفاق الطرفين.\n"
        "مادة 163: كل خطأ سبب ضرراً للغير يلزم من ارتكبه بالتعويض."
    )
    articles = split_by_articles(text)
    assert len(articles) == 2
    assert articles[0][0] == "147"
    assert "العقد شريعة المتعاقدين" in articles[0][1]
    assert articles[1][0] == "163"
    assert "كل خطأ سبب ضرراً" in articles[1][1]


def test_strip_html_noise_drops_scripts_nav_and_ads() -> None:
    html = (
        "<html><body>"
        "<nav>القائمة الرئيسية</nav>"
        "<div class='ads-banner'>إعلان تجاري</div>"
        "<script>alert(1)</script>"
        "<article class='reading-body padding-lg'><p>مادة 1: مصر دولة ذات سيادة.</p></article>"
        "<footer>جميع الحقوق محفوظة</footer>"
        "</body></html>"
    )
    cleaned = strip_html_noise(html)
    assert "مادة 1: مصر دولة ذات سيادة." in cleaned
    assert "القائمة الرئيسية" not in cleaned
    assert "إعلان تجاري" not in cleaned
    assert "alert" not in cleaned


def test_md5_dedup_detects_equivalent_arabic_articles() -> None:
    h1 = md5_dedup_hash("مادة 163: كل خطأ سبب ضرراً للغير يلزم من ارتكبه بالتعويض.")
    h2 = md5_dedup_hash("ماده ١٦٣:   كل خطا سبب ضررا للغير يلزم من ارتكبه بالتعويض.")
    assert h1 == h2


def test_end_to_end_data_pipeline_seed_clean_and_ingest(
    tmp_path: Path,
    memory_vector_store: VectorStoreService,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    seeded = seed_sample_snapshots(raw_dir)
    assert len(seeded) == 4

    counts = run_cleaning_pipeline(raw_dir, processed_dir)
    assert counts["constitution.jsonl"] == 2
    assert counts["statutes.jsonl"] == 3
    assert counts["public_cases.jsonl"] == 1

    ingested = ingest_directory(processed_dir, vector_store=memory_vector_store)
    assert ingested == 6

    citations, best_score = memory_vector_store.search_all(
        "ما هو تعويض الفصل التعسفي وفق المادة 122 من قانون العمل؟"
    )
    assert len(citations) >= 1
    assert best_score > 0.0
    assert any("122" in c.text or "الفصل التعسفي" in c.text for c in citations)


def test_private_company_strict_tenant_isolation(
    memory_vector_store: VectorStoreService,
) -> None:
    memory_vector_store.upsert_private_chunks(
        company_id="company-alpha",
        doc_title="عقد توريد ألفا",
        doc_type="contract",
        chunks=["يلتزم المورد بتسليم البضاعة لشركة ألفا خلال 15 يوماً وبشرط جزائي 50000 جنيه."],
    )
    memory_vector_store.upsert_private_chunks(
        company_id="company-beta",
        doc_title="عقد عمل بيتا",
        doc_type="contract",
        chunks=["بند سرية خاص بشركة بيتا يمنع المنافسة لمدة سنتين في القاهرة."],
    )

    alpha_results = memory_vector_store.search_private(
        "بند سرية المنافسة بيتا",
        company_id="company-alpha",
        top_k=5,
    )
    assert all(c.metadata["company_id"] == "company-alpha" for c in alpha_results)
    assert not any("بيتا" in c.text for c in alpha_results)

    with pytest.raises(ValueError):
        memory_vector_store.search_private("أي سؤال", company_id="")


def test_document_parser_docx_and_overlap_chunking() -> None:
    doc = DocxDocument()
    doc.add_paragraph("عقد إيجار تجاري لمدة خمس سنوات قابلة للتجديد.")
    buf = BytesIO()
    doc.save(buf)

    parser = DocumentParserService(chunk_size=100, overlap=20)
    chunks = parser.parse_and_chunk("lease.docx", buf.getvalue())
    assert len(chunks) == 1
    assert "عقد إيجار تجاري" in chunks[0]

    long_text = " ".join(["بند قانوني رقم " + str(i) for i in range(120)])
    split_chunks = chunk_text_with_overlap(long_text, chunk_size=200, overlap=40)
    assert len(split_chunks) > 2


def test_upload_company_document_endpoint(
    fake_embedder: FakeEmbeddingService,
    memory_vector_store: VectorStoreService,
) -> None:
    app = create_app(
        settings=Settings(_env_file=None, enable_redis_cache=False),
        embedding_service=fake_embedder,
        vector_store=memory_vector_store,
        check_health_dependencies=False,
    )
    with TestClient(app) as client:
        txt_bytes = "اتفاقية عدم إفشاء سرية بين شركة النيل والاستشاري القانوني.".encode("utf-8")
        resp = client.post(
            "/api/v1/company/nile-corp/documents",
            files={"file": ("nda.txt", txt_bytes, "text/plain")},
            data={"doc_title": "اتفاقية سرية النيل", "doc_type": "nda"},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["company_id"] == "nile-corp"
        assert body["doc_title"] == "اتفاقية سرية النيل"
        assert body["chunks_indexed"] == 1

        bad_resp = client.post(
            "/api/v1/company/nile-corp/documents",
            files={"file": ("malware.exe", b"1234", "application/octet-stream")},
        )
        assert bad_resp.status_code == 400


def test_hybrid_rerank_boosts_exact_article_and_arabic_lexical_match() -> None:
    from app.core.schemas import Citation, SourceType
    from app.services.vector_store import _hybrid_rerank

    candidates = [
        Citation(
            source_type=SourceType.CONSTITUTION,
            title="الدستور المصري - مادة 192",
            text="تتولى المحكمة الدستورية العليا دون غيرها الرقابة القضائية.",
            score=0.865,
            metadata={"article_number": "192"},
        ),
        Citation(
            source_type=SourceType.CONSTITUTION,
            title="الدستور المصري - مادة 97",
            text="التقاضي حق مصون ومكفول للكافة وتلتزم الدولة بتقريب جهات التقاضي.",
            score=0.855,
            metadata={"article_number": "97"},
        ),
    ]
    reranked = _hybrid_rerank("ما هو حق التقاضي في المادة 97 من الدستور؟", candidates, top_k=2)
    assert reranked[0].metadata["article_number"] == "97"


def test_build_law_overview_record_extracts_chapters_dynamically() -> None:
    from scripts.clean_and_chunk import build_law_overview_record

    sample_text = (
        "الكتاب الأول: أحكام ابتدائية\n"
        "مادة 1: تسري أحكام هذا القانون.\n"
        "الباب الأول: القواعد العمومية\n"
        "مادة 2: نص المادة الثانية.\n"
        "الكتاب الثاني: الجنايات والجنح\n"
        "مادة 3: نص المادة الثالثة.\n"
    )
    rec = build_law_overview_record(
        source_type="statute",
        metadata={"law_name": "قانون العقوبات المصري", "law_number": "58 لسنة 1937"},
        raw_text=sample_text,
        article_count=3,
        source_url="https://manshurat.org/node/14677",
    )
    assert rec is not None
    assert rec["article_number"] == "ملخص وهيكل القانون"
    assert "الكتاب الأول: أحكام ابتدائية" in rec["text"]
    assert "الكتاب الثاني: الجنايات والجنح" in rec["text"]



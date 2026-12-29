"""Deterministic legal harness around the 3B LLM to maximize accuracy and minimize hallucination.

Offloads retrieval quality, multi-turn disambiguation, evidence deduplication,
structured fact packing, zero-evidence abstention, and post-generation article
auditing away from the small language model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from app.core.schemas import Citation, SourceType
from app.services.document_parser import normalize_for_dedup
from app.services.router import ResolvedMode

# Arabic & English article/clause number extraction (matches "المادة 122", "مادة (315)", "Article 3", "Clause 4")
ARTICLE_NUM_RE = re.compile(
    r"(?:(?:لل|ال|ب|و)?ماد[ةه]\s*(?:رقم\s*)?\(?\s*(\d{1,4})\s*\)?|\b(?:article|clause|section)\s+(\d{1,4})\b)",
    re.I,
)

# Short or anaphoric follow-up cues in Egyptian Arabic & MSA
FOLLOWUP_CUES_RE = re.compile(
    r"(?:^|\s)(?:طب|طيب|يعني|وهل|وما|وكمان|وإيه|وايه|إيه تاني|ايه تاني|لو حصل|لو كان|في الحالة دي|"
    r"بالنسبة لده|والعقوبة|والاستثناء|والشروط|والإجراءات|والاجراءات|طب لو|وازاي|وإزاي|توضيح|مثال|"
    r"كمل|اشرح أكتر|اشرح اكتر|نفس الموضوع|في نفس|عليها|عليه|فيها|فيه|منها|منه)(?:\s|$|[؟?!،.])"
)

# Egyptian colloquial -> formal Egyptian statutory terminology (used ONLY for retrieval)
COLLOQUIAL_LEGAL_EXPANSIONS: Sequence[Tuple[re.Pattern[str], str]] = (
    (re.compile(r"فصلوني|اطردت|طردني|(?:ال)?فصل\s+(?:ال)?تعسفي|فصل\s+من\s+الشغل"), "الفصل التعسفي تعويض إنهاء عقد العمل بدون مبرر مشروع قانون العمل"),
    (re.compile(r"مرتبي|مرتب|أجري|القبض|مقبضتش"), "الأجر والمستحقات العمالية قانون العمل"),
    (re.compile(r"شيك|بدون رصيد|مرتد"), "جريمة إصدار شيك بدون رصيد قانون التجارة"),
    (re.compile(r"قايم[ةه]|منقولات|عفش"), "تبديد قائمة المنقولات الزوجية خيانة الأمانة مادة 341 عقوبات"),
    (re.compile(r"نفق[ةه]|مصروف|مش بيصرف|طلاق|خلع|حضان[ةه]|رؤي[ةه]"), "النفقة الزوجية الحضانة الطلاق الخلع قانون الأحوال الشخصية"),
    (re.compile(r"انستاباي|فودافون كاش|نصب|احتيال|بلوك|أونلاين|اونلاين|ابتزاز|تشهير"), "الاحتيال الإلكتروني جرائم تقنية المعلومات قانون 175 لسنة 2018 النصب"),
    (re.compile(r"إيجار|ايجار|صاحب الشق[ةه]|المالك|المستأجر|يطردني|طرد"), "عقد الإيجار الإخلاء والطرد القانون المدني قانون الإيجار"),
    (re.compile(r"سرق[ةه]|اتسرق|حرامي|نشل"), "جريمة السرقة والظروف المشددة قانون العقوبات"),
    (re.compile(r"ضرب|عاه[ةه]|مشاجر[ةه]|اعتداء"), "جريمة الضرب والجرح والعاهة المستديمة قانون العقوبات"),
    (re.compile(r"مخدرات|حشيش|ترامادول|تعاطي|اتجار"), "جرائم المخدرات التعاطي والاتجار قانون مكافحة المخدرات 182 لسنة 1960"),
    (re.compile(r"إيصال أمان[ةه]|ايصال امان[ةه]|وصل أمان[ةه]|وصل امان[ةه]"), "جريمة خيانة الأمانة إيصال الأمانة مادة 341 قانون العقوبات"),
    (re.compile(r"ميراث|ورث|ترك[ةه]"), "المواريث والتركة والامتناع عن تسليم الميراث قانون المواريث"),
    (re.compile(r"حجز|محضر|قسم|الشرط[ةه]|نياب[ةه]|حبس احتياطي"), "القبض والحبس الاحتياطي وضمانات المتهم قانون الإجراءات الجنائية"),
    (re.compile(r"تأمينات|معاش|استقال[ةه]|مكافأ[ةه]"), "التأمينات الاجتماعية والمعاشات قانون 148 لسنة 2019"),
)

# Trusted Egyptian legal & official domains for web search ranking
TRUSTED_LEGAL_DOMAINS: Dict[str, float] = {
    "manshurat.org": 0.28,
    "cc.gov.eg": 0.28,
    "egyls.com": 0.26,
    "egypt.gov.eg": 0.24,
    "moj.gov.eg": 0.24,
    "parliament.gov.eg": 0.22,
    "eastlaws.com": 0.20,
    "mohamah.net": 0.16,
    "youm7.com": 0.14,
    "ahram.org.eg": 0.12,
    "masrawy.com": 0.10,
    "elwatannews.com": 0.08,
    "almasryalyoum.com": 0.08,
}

AUTHORITY_LABELS: Dict[SourceType, str] = {
    SourceType.PRIVATE_CASE: "مستند شركة خاص",
    SourceType.CONSTITUTION: "نص دستوري رسمي",
    SourceType.STATUTE: "نص قانوني رسمي",
    SourceType.PUBLIC_CASE: "حكم قضائي رسمي",
    SourceType.WEB_SEARCH: "مصدر ويب قانوني",
}

_STOPWORDS: Set[str] = {
    "في", "من", "الي", "على", "علي", "عن", "مع", "ما", "هو", "هي", "هم",
    "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "او", "و", "ان", "لا",
    "لم", "لن", "قد", "كل", "بعد", "قبل", "عند", "بين", "اذا", "لو",
}


def extract_article_numbers(text: str) -> Set[str]:
    """Extract normalized Arabic/Latin article numbers mentioned in text."""
    norm = normalize_for_dedup(text)
    return {m.group(1) or m.group(2) for m in ARTICLE_NUM_RE.finditer(norm)}


def score_web_domain(url: str) -> float:
    """Return an authority bonus for trusted Egyptian legal domains."""
    if not url:
        return 0.0
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return 0.0
    for domain, bonus in TRUSTED_LEGAL_DOMAINS.items():
        if host == domain or host.endswith(f".{domain}"):
            return bonus
    return 0.0


def contextualize_query(
    query: str,
    history: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """Enrich short or anaphoric follow-up queries with the previous user topic for retrieval."""
    clean = query.strip()
    if not history:
        return clean

    word_count = len(clean.split())
    is_followup = word_count <= 7 or bool(FOLLOWUP_CUES_RE.search(clean))
    if not is_followup:
        return clean

    prior_user_turns = [
        str(m.get("content") or "").strip()
        for m in history
        if str(m.get("role") or "") == "user" and str(m.get("content") or "").strip()
    ]
    if not prior_user_turns:
        return clean

    last_topic = prior_user_turns[-1][:180]
    if last_topic in clean:
        return clean
    return f"{last_topic} — {clean}"


def expand_legal_query(query: str) -> str:
    """Append formal Egyptian statutory terms for colloquial queries (retrieval-only)."""
    additions: List[str] = []
    for pattern, expansion in COLLOQUIAL_LEGAL_EXPANSIONS:
        if pattern.search(query):
            additions.append(expansion)
    if not additions:
        return query
    merged_terms = " ".join(additions[:2])
    return f"{query} — {merged_terms}"


def _content_tokens(text: str) -> Set[str]:
    norm = normalize_for_dedup(text)
    return {
        tok
        for tok in re.findall(r"[\w\u0600-\u06FF]{2,}", norm)
        if tok not in _STOPWORDS
    }


def _is_near_duplicate(tokens_a: Set[str], tokens_b: Set[str], threshold: float = 0.72) -> bool:
    if not tokens_a or not tokens_b:
        return False
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return (inter / union) >= threshold


def deduplicate_citations(citations: Sequence[Citation], jaccard_threshold: float = 0.72) -> List[Citation]:
    """Remove duplicate or near-duplicate citations while preserving ranking order."""
    kept: List[Citation] = []
    kept_tokens: List[Set[str]] = []
    for cit in citations:
        toks = _content_tokens(f"{cit.title} {cit.text}")
        if any(_is_near_duplicate(toks, prev, threshold=jaccard_threshold) for prev in kept_tokens):
            continue
        kept.append(cit)
        kept_tokens.append(toks)
    return kept


def merge_and_rank_citations(
    qdrant_citations: Sequence[Citation],
    web_citations: Sequence[Citation],
    best_qdrant_score: float,
    high_confidence_threshold: float = 0.86,
    min_qdrant_floor: float = 0.65,
    max_total: int = 6,
) -> List[Citation]:
    """Merge private docs, Qdrant statutes/precedents, and web results without noise drowning authority."""
    private_only = [c for c in qdrant_citations if c.source_type == SourceType.PRIVATE_CASE]
    public_qdrant = [
        c
        for c in qdrant_citations
        if c.source_type != SourceType.PRIVATE_CASE and c.score >= min_qdrant_floor
    ]

    # Rank web citations by trusted Egyptian legal domain authority
    ranked_web = sorted(
        web_citations,
        key=lambda c: (
            score_web_domain(str(c.metadata.get("source_url") or "")),
            c.score,
        ),
        reverse=True,
    )

    if ranked_web:
        if best_qdrant_score >= high_confidence_threshold:
            # High-confidence verified Egyptian statute stays ahead of web snippets
            ordered = private_only + public_qdrant[:3] + ranked_web[:2]
        else:
            # Low Qdrant confidence: prioritize web results with supporting Qdrant citations
            ordered = private_only + ranked_web + public_qdrant[:2]
    else:
        ordered = private_only + public_qdrant

    deduped = deduplicate_citations(ordered)
    return deduped[:max_total]


def _truncate_at_sentence(text: str, max_chars: int) -> str:
    """Truncate legal text cleanly at a sentence boundary when possible."""
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean
    window = clean[:max_chars]
    for sep in (".\n", "。\n", "\n", "، ", ". ", "؛ "):
        pos = window.rfind(sep)
        if pos >= int(max_chars * 0.55):
            return window[: pos + len(sep)].rstrip() + "..."
    return window.rsplit(" ", 1)[0] + "..."


def extract_verified_fact_header(citations: Sequence[Citation]) -> str:
    """Build a compact verified-facts header (exact article & case numbers) for the 3B model."""
    if not citations:
        return ""
    articles: List[str] = []
    cases: List[str] = []
    seen_art: Set[str] = set()
    seen_case: Set[str] = set()

    for cit in citations:
        art = str(cit.metadata.get("article_number") or "").strip()
        law = str(cit.metadata.get("law_name") or "").strip()
        if art and art not in seen_art:
            seen_art.add(art)
            articles.append(f"مادة {art} ({law})" if law else f"مادة {art}")

        case_num = str(cit.metadata.get("case_number") or "").strip()
        year = str(cit.metadata.get("year") or "").strip()
        court = str(cit.metadata.get("court_name") or "محكمة النقض").strip()
        if case_num and case_num not in seen_case:
            seen_case.add(case_num)
            label = f"{court} طعن {case_num}" + (f" لسنة {year}" if year else "")
            cases.append(label)

    lines: List[str] = []
    if articles:
        lines.append("- المواد الموثقة في السند: " + " | ".join(articles[:6]))
    if cases:
        lines.append("- الأحكام القضائية الموثقة: " + " | ".join(cases[:3]))
    if not lines:
        return ""
    return "ملخص المراجع الموثقة (التزم بهذه الأرقام حرفياً ولا تخترع غيرها):\n" + "\n".join(lines)


def format_grounded_evidence(
    citations: Sequence[Citation],
    max_chars: int = 2800,
    max_per_citation: int = 800,
) -> str:
    """Format authority-labeled, sentence-truncated legal evidence blocks aligned with trained ChatML format."""
    if not citations:
        return "لا توجد نصوص قانونية أو أحكام مرفقة مطابقة لهذا السؤال في قاعدة البيانات الحالية."

    header = extract_verified_fact_header(citations)
    blocks: List[str] = []
    used = len(header) + 2 if header else 0

    for idx, citation in enumerate(citations, start=1):
        authority = AUTHORITY_LABELS.get(citation.source_type, "مصدر قانوني")
        excerpt = _truncate_at_sentence(citation.text, max_per_citation)
        block = f"[سند {idx} | {authority} | {citation.title}]\n{excerpt}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 5

    body = "\n\n---\n\n".join(blocks)
    # Place verified references AFTER the evidence blocks so `[سند 1 | ...]` matches the fine-tuned prompt prefix
    if header:
        return f"{body}\n\n{header}"
    return body


def build_no_evidence_reply(mode: ResolvedMode) -> str:
    """Deterministic safe abstention when neither Qdrant nor Web Search found any evidence."""
    if mode == "egyptian_colloquial":
        return (
            "بصراحة ملقيتش نص قانوني أو حكم قضائي موثّق ومطابق لسؤالك في قاعدة البيانات أو البحث الحالي، "
            "وعشان أكون أمين معاك مش هألّفلك أرقام مواد أو أحكام من عندي.\n\n"
            "جرب توضّح السؤال أكتر (مثلاً: اسم القانون أو رقم المادة أو تفاصيل الواقعة بالظبط) وهبحثلك تاني فورًا."
        )
    return (
        "عذراً، لم يتم العثور على نص قانوني أو حكم قضائي موثّق يطابق هذا السؤال في قاعدة البيانات أو البحث الحالي، "
        "وحرصاً على الدقة القانونية لا يمكنني افتراض أرقام مواد أو أحكام غير موثّقة.\n\n"
        "يرجى إعادة صياغة السؤال بتحديد اسم القانون أو رقم المادة أو تفاصيل الواقعة بشكل أدق."
    )


@dataclass(frozen=True)
class GroundingAudit:
    """Post-generation verification comparing cited article numbers against retrieved evidence."""

    grounded: bool
    cited_articles: List[str] = field(default_factory=list)
    verified_articles: List[str] = field(default_factory=list)
    unverified_articles: List[str] = field(default_factory=list)
    warning_note: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "grounded": self.grounded,
            "cited_articles": self.cited_articles,
            "verified_articles": self.verified_articles,
            "unverified_articles": self.unverified_articles,
            "warning_note": self.warning_note,
        }


def audit_grounding(
    answer_text: str,
    citations: Sequence[Citation],
    mode: ResolvedMode = "legal_irac",
) -> GroundingAudit:
    """Verify that every article number cited in the LLM answer exists in the retrieved evidence."""
    cited = sorted(extract_article_numbers(answer_text))
    if not cited:
        return GroundingAudit(grounded=True)

    evidence_articles: Set[str] = set()
    for cit in citations:
        meta_art = str(cit.metadata.get("article_number") or "").strip()
        if meta_art:
            m = re.match(r"(\d{1,4})", meta_art)
            if m:
                evidence_articles.add(m.group(1))
        evidence_articles.update(extract_article_numbers(f"{cit.title} {cit.text}"))

    verified = [a for a in cited if a in evidence_articles]
    unverified = [a for a in cited if a not in evidence_articles]

    if not unverified:
        return GroundingAudit(
            grounded=True,
            cited_articles=cited,
            verified_articles=verified,
            unverified_articles=[],
        )

    joined = "، ".join(f"مادة {a}" for a in unverified)
    if mode == "egyptian_colloquial":
        note = (
            f"\n\n> **تنبيه تدقيق آلي:** أرقام المواد ({joined}) اتذكرت في الشرح لكنها مش موجودة نصًا "
            "في المستندات المرفقة أعلاه — يُفضّل مراجعة نصها الرسمي قبل الاعتماد عليها."
        )
    else:
        note = (
            f"\n\n> **تنبيه تدقيق آلي:** وردت الإشارة إلى ({joined}) في الإجابة دون وجود نصها ضمن "
            "الأسانيد المسترجعة أعلاه؛ يُنصح بمراجعة النص الرسمي للتحقق قبل الاعتماد."
        )

    return GroundingAudit(
        grounded=False,
        cited_articles=cited,
        verified_articles=verified,
        unverified_articles=unverified,
        warning_note=note,
    )

"""Structured input parsing and understanding layer for MostasharQ.

Runs deterministically in <1 ms on CPU before retrieval and LLM generation to extract:
  - normalized query (ASCII digits, no tatweel/control chars)
  - primary legal intent (penalty, exception, deadline, comparison, procedure, article lookup, etc.)
  - mentioned Egyptian laws (including colloquial aliases)
  - exact article numbers, durations, and monetary amounts
  - follow-up & multi-document flags
  - retrieval enrichment hint & intent-specific prompt directive
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from app.services.document_parser import clean_arabic_text
from app.services.harness import FOLLOWUP_CUES_RE

UserIntent = Literal[
    "penalty_inquiry",
    "exception_inquiry",
    "deadline_or_number",
    "comparison",
    "procedure_steps",
    "article_lookup",
    "case_ruling_inquiry",
    "contract_review",
    "general_legal_qa",
]

# Match Arabic article references including optional "مكرر" suffix and ASCII/normalized digits
ARTICLE_REF_RE = re.compile(
    r"(?:لل|ال|ب|و)?ماد[ةه]\s*(?:رقم\s*)?\(?\s*(\d{1,4}(?:\s*مكرر(?:\s*[أبجدهوز])?)?)\s*\)?"
)

DURATION_RE = re.compile(
    r"(\d+\s*(?:يوم|أيام|ايام|يوماً|يوما|شهر|أشهر|اشهر|شهور|شهراً|سنة|سنوات|سنتين|سنه|عام|أعوام|عامين|ساعة|ساعات)"
    r"|(?:يومين|شهرين|سنتين|عامين|أسبوع|اسبوع|أسبوعين|اسبوعين))"
)

AMOUNT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?\s*(?:ألف|الف|مليون)?\s*(?:جنيه|جنيهاً|جنيها|ج\.م|دولار|%|في المائة|بالمئة|بالمية))"
)

# Ordered intent rules (most specific first)
INTENT_RULES: Sequence[Tuple[UserIntent, re.Pattern[str]]] = (
    (
        "comparison",
        re.compile(r"(الفرق بين|فرق بين|قارن|مقارنة|مقارنه|علاقة بين|علاقه بين|أيهما|ايهما|vs)", re.I),
    ),
    (
        "deadline_or_number",
        re.compile(r"(مدة|مهلة|مهله|كام يوم|كام شهر|كام سنة|كم يوم|كم شهر|كم سنة|نسبة|نسبه|تقادم|ميعاد|مواعيد|سقوط الحق|حد أقصى|حد أدنى)", re.I),
    ),
    (
        "penalty_inquiry",
        re.compile(r"(عقوب|يعاقب|حبس|سجن|مؤبد|إعدام|اعدام|غرامة|غرامه|جزاء|هيتسجن|يتحبس|مؤبد)", re.I),
    ),
    (
        "exception_inquiry",
        re.compile(r"(استثناء|استثناءات|إلا إذا|الا اذا|معفى|إعفاء|اعفاء|حالات عدم|متى لا ينطبق|امتى مش|بشرط)", re.I),
    ),
    (
        "case_ruling_inquiry",
        re.compile(r"(محكمة النقض|حكم نقض|الدستورية العليا|سابقة قضائية|مبدأ قضائي|الطعن رقم|طعن بالنقض|أحكام المحكمة)", re.I),
    ),
    (
        "contract_review",
        re.compile(r"(عقد|بند|شرط جزائي|توقيع|اتفاقية|اتفاقيه|فسخ عقد|إخلال بالعقد|مذكرة تفاهم|توكيل)", re.I),
    ),
    (
        "procedure_steps",
        re.compile(r"(إجراءات|اجراءات|خطوات|أعمل إيه|اعمل ايه|أتصرف إزاي|اتصرف ازاي|إزاي أرفع|ازاي ارفع|إزاي أعمل|ازاي اعمل|أبدأ بإيه|ابدا بايه|أقدم شكوى|اعمل محضر|محضر)", re.I),
    ),
)

# Canonical Egyptian law mapping from formal or colloquial terms
LAW_ALIAS_RULES: Sequence[Tuple[str, re.Pattern[str]]] = (
    ("دستور جمهورية مصر العربية 2014", re.compile(r"(الدستور|دستور|دستوري|دستورية)")),
    ("قانون العقوبات المصري", re.compile(r"(قانون العقوبات|العقوبات|جناية|جنحة|سرقة|نصب|قتل|تزوير|رشوة|سب وقذف)")),
    ("قانون الإجراءات الجنائية المصري", re.compile(r"(الإجراءات الجنائية|الاجراءات الجنائية|النيابة|حبس احتياطي|تفتيش|قبض|معارضة|استئناف جنائي)")),
    ("قانون العمل المصري", re.compile(r"(قانون العمل|فصل تعسفي|فصلوني|اطردت|صاحب العمل|صاحب الشغل|مرتب|أجر|مكافأة نهاية الخدمة|إجازات|استقالة|استمارة 6)")),
    ("قانون التأمينات الاجتماعية والمعاشات", re.compile(r"(التأمينات|تأمينات|معاش|معاشات|تأمين اجتماعي)")),
    ("قانون المرافعات المدنية والتجارية", re.compile(r"(المرافعات|صحيفة دعوى|إعلان قضائي|اختصاص محكمة|إشكال تنفيذ|استئناف مدني)")),
    ("قانون تأجير وبيع الأماكن وتنظيم العلاقة بين المؤجر والمستأجر", re.compile(r"(إيجار الأماكن|ايجار الاماكن|إيجار قديم|ايجار قديم|قانون الإيجار|المؤجر|المستأجر|طرد مستأجر|إخلاء شقة)")),
    ("قانون البناء الموحد المصري", re.compile(r"(البناء الموحد|ترخيص بناء|رخصة بناء|مخالفة بناء|إزالة عقار|هدم|تعلية)")),
    ("قانون مجلس الدولة المصري", re.compile(r"(مجلس الدولة|القضاء الإداري|قرار إداري|إلغاء قرار|طعن إداري)")),
    ("قانون قمع التدليس والغش", re.compile(r"(قمع التدليس|الغش التجاري|سلعة مغشوشة|منتهية الصلاحية|غش في السلعة)")),
    ("قانون تنظيم أوضاع وإجراءات التقاضي في الأحوال الشخصية", re.compile(r"(الأحوال الشخصية|الاحوال الشخصية|طلاق|خلع|نفقة|حضانة|رؤية|قائمة المنقولات|قايمة)")),
    ("قانون حماية حقوق الملكية الفكرية", re.compile(r"(الملكية الفكرية|براءة اختراع|علامة تجارية|حق المؤلف|حقوق النشر)")),
    ("قانون الاستثمار المصري", re.compile(r"(قانون الاستثمار|الاستثمار|حوافز الاستثمار|ترخيص مشروع)")),
    ("قانون الخدمة المدنية المصري", re.compile(r"(الخدمة المدنية|موظف حكومي|موظفي الدولة|ترقية|جزاء تأديبي)")),
    ("قانون السلطة القضائية المصري", re.compile(r"(السلطة القضائية|تعيين القضاة|التفتيش القضائي|مجلس القضاء الأعلى)")),
    ("قانون الأحزاب السياسية المصري", re.compile(r"(الأحزاب السياسية|تأسيس حزب|شؤون الأحزاب)")),
    ("قانون حالة الطوارئ المصري", re.compile(r"(حالة الطوارئ|قانون الطوارئ|أمن الدولة طوارئ)")),
    ("قانون تنظيم الحق في الاجتماعات العامة والمواكب والتظاهرات السلمية", re.compile(r"(قانون التظاهر|التظاهر|مظاهرة|إخطار التظاهر)")),
)

INTENT_DIRECTIVES: Dict[UserIntent, str] = {
    "penalty_inquiry": "ركّز في إجابتك على العقوبة أو الجزاء المنصوص عليه حرفياً في السند (حبس/سجن/غرامة/تعويض) مع حدودها وأي ظروف مشددة أو مخففة واردة.",
    "exception_inquiry": "ركّز على القاعدة العامة ثم وضّح بدقة كل استثناء أو شرط أو قيد مذكور في السند المرفق.",
    "deadline_or_number": "اذكر جميع المدد والمهل والنسب والمبالغ الرقمية حرفياً كما وردت في السند دون تقريب أو تخمين.",
    "comparison": "اعرض مقارنة منظمة وواضحة بين النصوص أو المفاهيم المذكورة في الأسانيد المرفقة مع إبراز أوجه الشبه والاختلاف.",
    "procedure_steps": "رتّب إجابتك في خطوات عملية متسلسلة وواضحة مدعومة بالسند القانوني والمستندات المطلوبة إن وردت في النص.",
    "article_lookup": "استند مباشرةً إلى المادة المطلوبة المذكورة في السند واشرح مضمونها بدقة وأمانة.",
    "case_ruling_inquiry": "وضّح المبدأ القانوني الذي أرسته المحكمة في الحكم المرفق وأثره العملي على المنازعات المماثلة.",
    "contract_review": "حلّل الالتزامات والحقوق والبنود التعاقدية والمخاطر المحتملة استناداً إلى السند والمستندات المرفقة.",
    "general_legal_qa": "",
}


@dataclass(frozen=True)
class ParsedInput:
    """Structured representation of a user query produced before retrieval and generation."""

    raw_query: str
    normalized_query: str
    intent: UserIntent
    detected_laws: List[str] = field(default_factory=list)
    article_numbers: List[str] = field(default_factory=list)
    durations: List[str] = field(default_factory=list)
    monetary_amounts: List[str] = field(default_factory=list)
    is_followup: bool = False
    needs_multidoc: bool = False
    sub_queries: List[str] = field(default_factory=list)
    retrieval_hint: str = ""
    prompt_directive: str = ""

    def to_metadata(self) -> Dict[str, Any]:
        """Return a compact JSON-serializable summary for SSE metadata/observability."""
        return asdict(self)


def split_compound_query(query: str) -> List[str]:
    """Split simple two-topic Arabic penalty/legal queries like 'عقوبة السرقة والقتل العمد'."""
    clean = clean_arabic_text(query)
    match = re.match(
        r"^(عقوب[ةه]|حكم|إجراءات|اجراءات|شروط|مدة|غرامة|غرامه)\s+(ال\S{3,}(?:\s+[^\sو]{2,})?)\s+و(ال\S{3,}(?:\s+\S{2,})?)\s*[؟?]*$",
        clean,
    )
    if not match:
        return []
    prefix, part_a, part_b = match.group(1), match.group(2).strip(), match.group(3).strip()
    if part_a == part_b:
        return []
    return [f"{prefix} {part_a}", f"{prefix} {part_b}"]


def _extract_unique(pattern: re.Pattern[str], text: str, limit: int = 6) -> List[str]:
    hits: List[str] = []
    seen = set()
    for match in pattern.finditer(text):
        val = match.group(1).strip()
        if val and val not in seen:
            seen.add(val)
            hits.append(val)
        if len(hits) >= limit:
            break
    return hits


def parse_user_input(
    query: str,
    history: Optional[Sequence[Dict[str, str]]] = None,
) -> ParsedInput:
    """Parse and understand a raw user message into structured legal signals."""
    raw = query or ""
    normalized = clean_arabic_text(raw)

    article_numbers = _extract_unique(ARTICLE_REF_RE, normalized, limit=6)
    durations = _extract_unique(DURATION_RE, normalized, limit=5)
    monetary_amounts = _extract_unique(AMOUNT_RE, normalized, limit=5)

    detected_laws: List[str] = []
    for canonical_law, pattern in LAW_ALIAS_RULES:
        if pattern.search(normalized):
            detected_laws.append(canonical_law)

    # Intent classification (explicit article lookup when asking directly about a specific article)
    intent: UserIntent = "general_legal_qa"
    for candidate_intent, pattern in INTENT_RULES:
        if pattern.search(normalized):
            intent = candidate_intent
            break
    if intent == "general_legal_qa" and article_numbers:
        intent = "article_lookup"

    # Follow-up detection only makes sense when prior turns exist
    has_history = bool(history)
    is_followup = bool(
        has_history
        and (len(normalized.split()) <= 9 or FOLLOWUP_CUES_RE.search(normalized))
    )

    sub_queries = split_compound_query(normalized)
    needs_multidoc = bool(
        intent == "comparison"
        or len(article_numbers) >= 2
        or len(detected_laws) >= 2
        or len(sub_queries) >= 2
    )

    # Build lightweight retrieval hint (never replaces original wording)
    hint_parts: List[str] = []
    for law in detected_laws[:2]:
        if law not in normalized:
            hint_parts.append(law)
    retrieval_hint = " ".join(hint_parts).strip()

    return ParsedInput(
        raw_query=raw,
        normalized_query=normalized,
        intent=intent,
        detected_laws=detected_laws,
        article_numbers=article_numbers,
        durations=durations,
        monetary_amounts=monetary_amounts,
        is_followup=is_followup,
        needs_multidoc=needs_multidoc,
        sub_queries=sub_queries,
        retrieval_hint=retrieval_hint,
        prompt_directive=INTENT_DIRECTIVES.get(intent, ""),
    )

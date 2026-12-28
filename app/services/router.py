"""Pre-LLM scope guardrail and response mode detector (zero LLM/CPU cost)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal, Optional

from app.core.schemas import ResponseMode

ResolvedMode = Literal["legal_irac", "egyptian_colloquial"]

OUT_OF_SCOPE_FORMAL = (
    "عذراً، أنا مستشارَك (MostasharQ) — مساعد قانوني متخصص حصرياً في القانون المصري "
    "والمسائل القانونية والتعاقدية. لا أستطيع الإجابة عن أسئلة خارج النطاق القانوني. "
    "يرجى طرح سؤال يتعلق بالقانون المصري أو العقود أو الحقوق والالتزامات القانونية."
)

OUT_OF_SCOPE_COLLOQUIAL = (
    "آسف جداً، أنا مستشارَك — مساعد قانوني متخصص في القانون المصري والعقود والمشاكل القانونية بس، "
    "ومقدرش أساعد في مواضيع خارج القانون. لو عندك أي سؤال قانوني أو يخص عقد أو حقك في الشغل "
    "أو الإيجار أو أي قضية، اسألني وأنا معاك!"
)

# High-signal Egyptian & Arabic legal vocabulary (plus English legal terms)
LEGAL_KEYWORDS = (
    # Core legal concepts
    "قانون", "قانوني", "قانونية", "دستور", "دستوري", "مادة", "مواد", "تشريع", "لائحة",
    "عقد", "عقود", "بند", "بنود", "اتفاقية", "تعاقد", "تعاقدي", "فسخ", "بطلان", "التزام",
    "شرط جزائي", "تعويض", "ضرر", "مسؤولية", "مسئولية", "تقادم", "كفالة", "تحكيم",
    # Courts & procedures
    "محكمة", "قضاء", "قاضي", "قضية", "قضايا", "دعوى", "دعاوى", "طعن", "نقض", "استئناف",
    "حكم", "أحكام", "محامي", "محاماة", "نيابة", "تحقيق", "محضر", "بلاغ", "شكوى", "إنذار",
    "توكيل", "شهر عقاري", "توثيق", "تنفيذ", "حجز", "إشكال", "اختصاص", "ميعاد", "مدد",
    # Labor law
    "قانون العمل", "عقد عمل", "عقد العمل", "علاقة العمل", "مكتب عمل", "محكمة عمالية",
    "عامل", "موظف", "صاحب العمل", "فصل تعسفي", "فصل من الشغل", "استقالة", "مرتب", "أجر",
    "تأمينات", "إجازة", "مكافأة", "نهاية الخدمة", "فترة اختبار", "اطردت", "فصلوني", "الشغل",
    # Civil / Real estate / Commercial
    "إيجار", "ايجار", "مستأجر", "مؤجر", "ملاك", "ملكية", "بيع", "شراء", "شقة", "عقار",
    "تمليك", "تسجيل", "تعدي", "حيازة", "رهن", "شركة", "شركات", "تجاري", "سجل تجاري",
    "ضرائب", "ضريبة", "شيك", "إيصال أمانة", "ايصال امانة", "كمبيالة", "مديونية", "دين",
    "إفلاس", "غرامة", "مخالفة", "ترخيص", "سجل", "براءة اختراع", "ملكية فكرية",
    # Criminal law & cybercrime / everyday Egyptian disputes
    "جريمة", "جنحة", "جناية", "عقوبة", "حبس", "سجن", "سرقة", "اتسرق", "سرق", "نصب",
    "اتنصب", "ضحك عليا", "تزوير", "سب", "قذف", "شتم", "شتمني", "سبني", "تهديد", "هددني",
    "ابتزاز", "ابتزني", "تشهير", "جرائم إلكترونية", "مباحث الإنترنت", "مباحث الانترنت",
    "تهكير", "اختراق", "تبديد", "خيانة أمانة", "دفاع شرعي", "تصالح", "ضرب", "ضربني",
    "تحرش", "حادثة", "خبطني", "قسم الشرطة", "الشرطة", "النجدة", "مباحث",
    # Online fraud, financial transfers & consumer rights (Egyptian colloquial)
    "انستاباي", "إنستاباي", "instapay", "فودافون كاش", "محفظة إلكترونية", "تحويل بنكي",
    "حولت فلوس", "حولتله", "بعتله فلوس", "فلوس", "أرجع فلوسي", "يرجع الفلوس", "بلوك",
    "حماية المستهلك", "استرجاع", "مغشوش", "فاتورة", "ضمان", "حقي", "آخد حقي",
    "أتصرف إزاي", "إزاي أتصرف", "ازاي اتصرف", "مرور", "رخصة", "تجنيد", "فيش",
    # Personal status
    "أحوال شخصية", "احوال شخصية", "زواج", "طلاق", "خلع", "نفقة", "حضانة", "رؤية",
    "قائمة منقولات", "قايمة", "مؤخر", "ميراث", "مواريث", "ورث", "الورث", "وصية",
    "نسب", "تمكين", "جوزي", "مراتي", "بيصرف", "طردني", "صاحب الشقة",
    # English legal terms
    "law", "legal", "statute", "constitution", "contract", "clause", "nda", "court",
    "lawsuit", "arbitration", "compensation", "termination", "labor", "lease", "penalty",
    "liability", "cassation", "egyptian law",
)

# Clear non-legal intents (rejected unless legal keywords are also present)
NON_LEGAL_PATTERNS = re.compile(
    r"(?i)("
    r"طريقة عمل|وصفة|أكلة|طبخ|ملوخية|كشري|بيتزا|سعرات|"
    r"ماتش|مباراة|كرة قدم|الأهلي|الزمالك|الدوري|هدف|"
    r"نكتة|احكيلي نكتة|قول نكتة|غنيلي|أغنية|فيلم|مسلسل|"
    r"الطقس|درجة الحرارة|الجو النهارده|"
    r"اكتب كود|برمجة|بايثون|جافاسكريبت|python|javascript|html|css|sql|"
    r"علاج الصداع|دواء|وصفة طبية|روشتة|"
    r"recipe|weather|football|write code|joke"
    r")"
)

# Egyptian colloquial markers
COLLOQUIAL_MARKERS = (
    "إيه", "ايه", "إزاي", "ازاي", "عايز", "عايزة", "محتاج", "محتاجة",
    "عشان", "علشان", "ينفع", "ممكن أعمل", "أعمل إيه", "اعمل ايه",
    "بالظبط", "بتاع", "بتاعي", "بتاعت", "دلوقتي", "كده", "كدا",
    "مش ", "معايا", "عندي", "فصلوني", "اطردت", "حقي", "مرتبي",
    "شقتي", "جوزي", "مراتي", "قايمة", "القايمة", "لو سمحت", "يا ريت", "ياريت",
    "إمتى", "امتى", "فين", "ليه",
)

FORMAL_MARKERS = (
    "ما هو", "ما هي", "ما حكم", "التكييف القانوني", "وفقاً", "وفقا",
    "طبقاً", "طبقا", "بمقتضى", "أحكام القانون", "الطعن بالنقض",
    "المسؤولية التقصيرية", "المسؤولية العقدية", "الآثار القانونية",
    "الدفع بـ", "المادة", "القانون المدني", "قانون العمل", "قانون العقوبات",
)

COMPANY_DOC_HINTS = (
    "مستند", "مذكرة", "ملف", "تقرير", "سياسة", "لائحة", "اتفاق", "طرف",
    "التزامات", "حقوق", "شروط", "مخالفة", "مراجعة", "تلخيص", "ملخص",
    "document", "memo", "policy", "agreement", "terms",
)


@dataclass(frozen=True)
class RouteDecision:
    """Result of pre-LLM scope filtering and mode classification."""

    in_scope: bool
    mode: ResolvedMode
    refusal_message: Optional[str] = None


class QueryRouterService:
    """Fast deterministic router keeping non-legal queries away from llama-server."""

    @staticmethod
    def detect_mode(query: str, requested_mode: ResponseMode = ResponseMode.AUTO) -> ResolvedMode:
        """Select legal_irac vs egyptian_colloquial based on request or dialect signals."""
        if requested_mode == ResponseMode.LEGAL_IRAC:
            return "legal_irac"
        if requested_mode == ResponseMode.EGYPTIAN_COLLOQUIAL:
            return "egyptian_colloquial"

        text = f" {query.strip()} "
        colloquial_hits = sum(1 for m in COLLOQUIAL_MARKERS if m in text)
        formal_hits = sum(1 for m in FORMAL_MARKERS if m in text)

        if colloquial_hits > formal_hits and colloquial_hits >= 1:
            return "egyptian_colloquial"
        return "legal_irac"

    @staticmethod
    def is_legal_query(query: str, has_company_context: bool = False) -> bool:
        """Determine whether the query falls within Egyptian legal / contractual scope."""
        normalized = query.strip().lower()
        if len(normalized) < 3:
            return False

        has_legal_signal = any(kw in normalized for kw in LEGAL_KEYWORDS)
        if has_legal_signal:
            return True

        if NON_LEGAL_PATTERNS.search(normalized):
            return False

        if has_company_context and any(hint in normalized for hint in COMPANY_DOC_HINTS):
            return True

        return False

    def route(
        self,
        query: str,
        requested_mode: ResponseMode = ResponseMode.AUTO,
        has_company_context: bool = False,
    ) -> RouteDecision:
        """Classify mode and enforce pre-LLM scope guardrail."""
        mode = self.detect_mode(query, requested_mode=requested_mode)
        in_scope = self.is_legal_query(query, has_company_context=has_company_context)
        if not in_scope:
            refusal = (
                OUT_OF_SCOPE_COLLOQUIAL
                if mode == "egyptian_colloquial"
                else OUT_OF_SCOPE_FORMAL
            )
            return RouteDecision(in_scope=False, mode=mode, refusal_message=refusal)
        return RouteDecision(in_scope=True, mode=mode)

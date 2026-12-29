"""Lightweight pre-LLM scope guardrail and dialect router (no hardcoded legal lookup tables)."""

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

IDENTITY_PATTERNS = re.compile(
    r"(?:انت مين|أنت مين|مين انت|مين أنت|عرفني بنفسك|عرف نفسك|من أنت|من انت|"
    r"بتعمل ايه|بتعمل إيه|تقدر تساعدني في ايه|تقدر تساعدني في إيه|"
    r"who are you|what can you do)",
    re.I,
)

GREETING_PATTERNS = re.compile(
    r"^\s*(?:اهلا|أهلا|أهلاً|اهلاً|السلام عليكم|سلام عليكم|ازيك|إزيك|عامل ايه|عامل إيه|صباح الخير|مساء الخير|مرحبا|مرحباً|هاي|هلو|hi|hello|hey)\s*[؟?؟!.]*\s*$",
    re.I,
)

THANKS_PATTERNS = re.compile(
    r"^\s*(?:(?:تمام|طيب|اوك|أوك|حاضر|ممتاز|حلو|رائع|فهمت|وصلت|خلاص)\s+)?(?:شكرا|شكراً|بشكرك|اشكرك|أشكرك|متشكر|تسلم|تسلم ايدك|تسلم إيدك|كتر خيرك|الله يخليك|يعطيك العافية|جزاك الله خيرا|جزاك الله خيراً|thanks|thank you|thx)(?:\s+(?:جدا|جداً|أوي|اوي|كتير|كثير|لك|ليك|يا\s+\S+))*\s*[!.]*\s*$",
    re.I,
)

IDENTITY_REPLY = (
    "أهلاً بك! أنا **مستشارَك (MostasharQ)** — مساعدك القانوني الذكي المتخصص في **القانون المصري**.\n\n"
    "أقدر أساعدك في:\n"
    "- شرح وتفسير مواد الدستور والقوانين المصرية (العمل، العقوبات، الإجراءات الجنائية، الأحوال الشخصية، التأمينات، المرافعات، الاستثمار، وغيرها).\n"
    "- الاستشهاد بأحكام محكمة النقض والمحكمة الدستورية العليا.\n"
    "- تحليل العقود ومستندات الشركات الخاصة بشكل معزول وسري.\n\n"
    "اتفضل اسألني أي سؤال قانوني بالفصحى أو بالعامية المصرية!"
)

GREETING_REPLY = (
    "أهلاً وسهلاً بك في **مستشارَك**! إزيك؟ اتفضل قولي سؤالك القانوني أو المشكلة اللي بتواجهك "
    "بالفصحى أو بالعامية المصرية وأنا هساعدك بالسند القانوني والخطوات العملية."
)

THANKS_REPLY = "العفو تحت أمرك في أي وقت! لو عندك أي سؤال قانوني تاني أنا موجود."

# High-level legal override signals (so e.g. "مسؤولية الطبيب القانونية" is never rejected)
LEGAL_OVERRIDE_RE = re.compile(
    r"(قانون|دستور|محكمة|محامي|قضية|دعوى|عقد|تعويض|محضر|بلاغ|شرطة|نيابة|عقوبة|مادة|legal|law|court|contract)",
    re.I,
)

# Reject only clearly non-legal intents (cooking, sports, entertainment, coding, weather, jokes)
NON_LEGAL_PATTERNS = re.compile(
    r"(?i)("
    r"طريقة عمل|وصفة|أكلة|طبخ|ملوخية|كشري|بيتزا|سعرات|"
    r"ماتش|مباراة|كرة قدم|الأهلي|الزمالك|الدوري|"
    r"نكتة|احكيلي نكتة|قول نكتة|غنيلي|أغنية|فيلم|مسلسل|"
    r"الطقس|درجة الحرارة|الجو النهارده|"
    r"اكتب كود|برمجة|بايثون|جافاسكريبت|python|javascript|html|css|sql|"
    r"علاج الصداع|وصفة طبية|روشتة|"
    r"recipe|weather|football|write code|joke"
    r")"
)

# Egyptian colloquial markers for auto-selecting legal_irac vs egyptian_colloquial
COLLOQUIAL_MARKERS = (
    "إيه", "ايه", "إزاي", "ازاي", "عايز", "عايزة", "محتاج", "محتاجة",
    "عشان", "علشان", "ينفع", "ممكن أعمل", "أعمل إيه", "اعمل ايه",
    "بالظبط", "بتاع", "بتاعي", "بتاعت", "دلوقتي", "كده", "كدا",
    "مش ", "معايا", "عندي", "فصلوني", "اطردت", "حقي", "مرتبي",
    "شقتي", "جوزي", "مراتي", "قايمة", "لو سمحت", "يا ريت", "ياريت",
    "إمتى", "امتى", "فين", "ليه", "أتصرف", "اتصرف", "لحد",
)

FORMAL_MARKERS = (
    "ما هو", "ما هي", "ما حكم", "التكييف القانوني", "وفقاً", "وفقا",
    "طبقاً", "طبقا", "بمقتضى", "أحكام القانون", "الطعن بالنقض",
    "المسؤولية التقصيرية", "المسؤولية العقدية", "الآثار القانونية",
    "المادة", "القانون المدني", "قانون العمل", "قانون العقوبات",
)


@dataclass(frozen=True)
class RouteDecision:
    """Result of pre-LLM scope filtering and mode classification."""

    in_scope: bool
    mode: ResolvedMode
    refusal_message: Optional[str] = None
    direct_reply: Optional[str] = None


class QueryRouterService:
    """Fast pre-LLM router: blocks clear non-legal chatter and detects formal vs colloquial Arabic."""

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
        """Allow all legitimate legal/dispute queries; block only clear non-legal chatter."""
        normalized = query.strip()
        if len(normalized) < 3:
            return False

        if LEGAL_OVERRIDE_RE.search(normalized):
            return True

        if NON_LEGAL_PATTERNS.search(normalized):
            return False

        return True

    def route(
        self,
        query: str,
        requested_mode: ResponseMode = ResponseMode.AUTO,
        has_company_context: bool = False,
    ) -> RouteDecision:
        """Classify mode, handle direct greetings/identity, and enforce non-legal guardrail."""
        mode = self.detect_mode(query, requested_mode=requested_mode)
        clean = query.strip()

        if len(clean) <= 80 and IDENTITY_PATTERNS.search(clean) and not LEGAL_OVERRIDE_RE.search(clean):
            return RouteDecision(in_scope=True, mode=mode, direct_reply=IDENTITY_REPLY)
        if GREETING_PATTERNS.match(clean):
            return RouteDecision(in_scope=True, mode=mode, direct_reply=GREETING_REPLY)
        if THANKS_PATTERNS.match(clean):
            return RouteDecision(in_scope=True, mode=mode, direct_reply=THANKS_REPLY)

        in_scope = self.is_legal_query(query, has_company_context=has_company_context)
        if not in_scope:
            refusal = (
                OUT_OF_SCOPE_COLLOQUIAL
                if mode == "egyptian_colloquial"
                else OUT_OF_SCOPE_FORMAL
            )
            return RouteDecision(in_scope=False, mode=mode, refusal_message=refusal)
        return RouteDecision(in_scope=True, mode=mode)

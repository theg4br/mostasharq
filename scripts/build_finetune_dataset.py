#!/usr/bin/env python3
"""Build a clean, ready-to-upload SFT fine-tuning dataset for MostasharQ (Qwen2.5-3B-Instruct).

Generates OpenAI/ChatML `messages` JSONL files compatible with Unsloth, TRL SFTTrainer,
LLaMA-Factory, Axolotl, and Hugging Face Datasets:
  - data/finetune/train.jsonl (90%)
  - data/finetune/eval.jsonl  (10%)

Design goals:
  1. 100% grounded in real Egyptian Constitution, statutes, and Court of Cassation / SCC rulings.
  2. Natural, fluent Arabic (both formal MSA and Egyptian colloquial) with ZERO rigid IRAC templates.
  3. Multi-turn follow-up conversations so the 3B model handles ChatGPT-style back-and-forth.
  4. Explicit anti-hallucination examples (refusing to invent articles when context is insufficient).
  5. Natural identity, greetings, and out-of-scope refusals baked into the weights.

Usage:
    python scripts/build_finetune_dataset.py --input-dir data/processed --output-dir data/finetune
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import (  # noqa: E402
    EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
    LEGAL_IRAC_SYSTEM_PROMPT,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("build_finetune_dataset")

PENALTY_RE = re.compile(
    r"(يعاقب|الحبس|السجن|الإعدام|غرامة|الغرامة|المؤبد|المشدد|بالتعويض|تعويض|جزاء)"
)
EXCEPTION_RE = re.compile(r"(إلا إذا|مع ذلك|ومع ذلك|باستثناء|ما لم|على أنه|بشرط)")
CONDITION_RE = re.compile(r"(إذا|متى|كل من|يجب|يلتزم|يشترط|لا يجوز)")

FORMAL_QUESTION_TEMPLATES = (
    "اشرح لي مضمون {ref} بشكل واضح ومفصّل.",
    "ما هو الحكم القانوني الوارد في {ref}؟",
    "ما الذي تنص عليه {ref} وما آثارها القانونية؟",
    "وضّح لي القاعدة القانونية في {ref} وشروط تطبيقها.",
)

COLLOQUIAL_QUESTION_TEMPLATES = (
    "ممكن تشرحلي {ref} بالعامية المصرية البسيطة؟",
    "إيه معنى {ref} ببساطة وإزاي بتتطبق في الواقع؟",
    "فهمني {ref} كأني مش محامي، إيه اللي المفروض أعرفه منها؟",
    "إيه اللي بتقوله {ref} بالظبط وبشكل عملي؟",
)

CASE_QUESTION_TEMPLATES = (
    "ما هو المبدأ القانوني المستفاد من هذا الحكم الصادر عن {court}؟",
    "لخّص لي ما قررته {court} في هذا الحكم وأثره العملي.",
    "اشرحلي بالعامية المصرية إيه اللي قالته {court} في الحكم ده؟",
)

FORBIDDEN_TEMPLATE_MARKERS = ("[الموضوع]", "[الحكم القانوني]", "[تطبيق الحكم]", "**الوقائع:**")


def _clean_excerpt(text: str, max_chars: int = 950) -> str:
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def _strip_bracket_header(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        return "\n".join(lines[1:]).strip()
    return text.strip()


def _format_ref(rec: Dict[str, Any]) -> str:
    law = str(rec.get("law_name") or "القانون المصري").strip()
    art = str(rec.get("article_number") or "").strip()
    law_num = str(rec.get("law_number") or "").strip()
    if art and art != "ملخص وهيكل القانون":
        base = f"المادة {art} من {law}"
        return f"{base} (رقم {law_num})" if law_num else base
    return f"{law} (رقم {law_num})" if law_num else law


def _extract_key_sentences(body: str, max_sentences: int = 4) -> List[str]:
    clean = re.sub(r"^(?:ال)?مادة\s*\(?\s*\d+(?:\s*مكرر(?:\s*[أبجدهوز])?)?\s*\)?\s*[:\-–]?\s*", "", body).strip()
    parts = re.split(r"(?<=[.؟؛\n])\s+", clean)
    sentences = [p.strip() for p in parts if len(p.strip()) >= 18]
    return sentences[:max_sentences] if sentences else ([clean] if clean else [])


def _build_user_turn(context_title: str, context_text: str, question: str) -> str:
    return (
        f"السند القانوني المرفق:\n[سند 1 | {context_title}]\n{context_text}\n\n"
        f"سؤال المستخدم:\n{question}"
    )


def _synthesize_formal_explanation(rec: Dict[str, Any], rng: random.Random) -> Dict[str, Any] | None:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 85 or len(body) > 1600:
        return None

    ref = _format_ref(rec)
    sentences = _extract_key_sentences(body, max_sentences=5)
    if not sentences:
        return None

    lead = sentences[0]
    details = sentences[1:]
    has_penalty = bool(PENALTY_RE.search(body))
    has_exception = bool(EXCEPTION_RE.search(body))
    has_condition = bool(CONDITION_RE.search(body))

    paragraphs: List[str] = [
        f"تقرر **{ref}** قاعدة قانونية واضحة مفادها أن {lead}"
    ]
    if details:
        bullet_lines = "\n".join(f"- {s}" for s in details[:3])
        paragraphs.append(f"وتتضمن المادة التفصيلات والضوابط التالية:\n{bullet_lines}")

    notes: List[str] = []
    if has_condition:
        notes.append("يُشترط لإعمال هذا النص تحقق الشروط والوقائع المحددة صراحةً في متنه دون توسع في التفسير.")
    if has_penalty:
        notes.append("رتّب المشرّع أثراً قانونياً أو جزاءً محدداً عند مخالفة أحكام هذه المادة وفق الحدود المنصوص عليها فيها.")
    if has_exception:
        notes.append("يُراعى وجود استثناء أو قيد وارد في النص يجب التحقق منه قبل تطبيق القاعدة العامة على أي حالة عملية.")
    if notes:
        paragraphs.append("**نقاط عملية مهمة عند التطبيق:**\n" + "\n".join(f"- {n}" for n in notes))

    answer = "\n\n".join(paragraphs)
    question = rng.choice(FORMAL_QUESTION_TEMPLATES).format(ref=ref)
    user_msg = _build_user_turn(ref, _clean_excerpt(rec["text"]), question)

    return {
        "messages": [
            {"role": "system", "content": LEGAL_IRAC_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": answer},
        ]
    }


def _synthesize_colloquial_explanation(rec: Dict[str, Any], rng: random.Random) -> Dict[str, Any] | None:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 85 or len(body) > 1500:
        return None

    ref = _format_ref(rec)
    sentences = _extract_key_sentences(body, max_sentences=4)
    if not sentences:
        return None

    lead = sentences[0]
    rest = sentences[1:]
    has_penalty = bool(PENALTY_RE.search(body))
    has_exception = bool(EXCEPTION_RE.search(body))

    parts: List[str] = [
        f"ببساطة، **{ref}** بتتكلم عن قاعدة مهمة جداً في القانون المصري، وخلاصتها إن {lead}"
    ]
    if rest:
        parts.append("والتفاصيل اللي تهمك في المادة دي:\n" + "\n".join(f"- {s}" for s in rest[:3]))

    tips: List[str] = []
    if has_penalty:
        tips.append("المادة بتحدد جزاء أو عقوبة واضحة في حالة المخالفة، فمهم تلتزم بالضوابط المذكورة فيها أو تثبت حقك بالمستندات لو تضررت.")
    if has_exception:
        tips.append("خلي بالك إن فيه استثناء أو شرط مذكور جوه النص نفسه، فلازم تتأكد هل حالتك بتنطبق على القاعدة ولا على الاستثناء.")
    tips.append("لو عندك واقعة معينة مرتبطة بالمادة دي، احكيلي تفاصيلها وهقولك الخطوات العملية اللي تعملها بالترتيب.")
    parts.append("نصيحة عملية ليك:\n" + "\n".join(f"- {t}" for t in tips))

    answer = "\n\n".join(parts)
    question = rng.choice(COLLOQUIAL_QUESTION_TEMPLATES).format(ref=ref)
    user_msg = _build_user_turn(ref, _clean_excerpt(rec["text"]), question)

    return {
        "messages": [
            {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": answer},
        ]
    }


def _synthesize_multiturn_chat(rec: Dict[str, Any], rng: random.Random) -> Dict[str, Any] | None:
    """Build a realistic 2-turn conversation (formal Q -> colloquial or detail follow-up)."""
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 110 or len(body) > 1400:
        return None

    ref = _format_ref(rec)
    sentences = _extract_key_sentences(body, max_sentences=4)
    if len(sentences) < 2:
        return None

    q1 = f"إيه اللي بتنص عليه {ref}؟"
    a1 = (
        f"بناءً على السند المرفق، **{ref}** بتنص على أن {sentences[0]}\n\n"
        f"كما توضح المادة أيضاً أن {sentences[1]}"
    )

    followups: List[Tuple[str, str]] = [
        (
            "طيب قولي الخلاصة العملية في نقطتين بسرعة؟",
            f"الخلاصة العملية من **{ref}**:\n"
            f"- النقطة الأساسية: {sentences[0]}\n"
            f"- التفصيل المكمل: {sentences[1]}\n"
            f"ولو هتستخدم النص ده في شكوى أو دعوى، احتفظ بكل المستندات والأدلة اللي تثبت توافر شروط المادة.",
        ),
        (
            "هل فيه استثناء أو شرط مهم في المادة دي آخد بالي منه؟",
            (
                f"أيوة، في **{ref}** مهم تركز على الشروط والاستثناءات الواردة في النص نفسه: {sentences[-1]} "
                f"لأن تطبيق المادة مرتبط بتحقق الضوابط دي حرفياً."
                if EXCEPTION_RE.search(body) or CONDITION_RE.search(body)
                else f"النص المرفق من **{ref}** يضع القاعدة بشكل مباشر دون استثناءات إضافية مذكورة في نفس الفقرة، "
                f"وتنصب القاعدة على أن {sentences[0]}"
            ),
        ),
    ]
    q2, a2 = rng.choice(followups)

    return {
        "messages": [
            {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_turn(ref, _clean_excerpt(rec["text"]), q1)},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": q2},
            {"role": "assistant", "content": a2},
        ]
    }


def _synthesize_public_case_example(rec: Dict[str, Any], rng: random.Random) -> Dict[str, Any] | None:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 100 or len(body) > 1600:
        return None

    court = str(rec.get("court_name") or "محكمة النقض المصرية").strip()
    topic = str(rec.get("topic") or "مبدأ قضائي").strip()
    sentences = _extract_key_sentences(body, max_sentences=4)
    if not sentences:
        return None

    is_colloquial = rng.random() < 0.45
    if is_colloquial:
        q = f"اشرحلي بالعامية المصرية إيه اللي قررته {court} في الحكم ده؟"
        a = (
            f"في الحكم ده الصادر عن **{court}** (بخصوص: {topic})، المحكمة حسمت نقطة مهمة جداً:\n\n"
            + "\n".join(f"- {s}" for s in sentences[:3])
            + "\n\nالخلاصة إن المبدأ القضائي ده بيعتبر سابقة قوية تقدر تستشهد بيها لو عندك حالة مشابهة قدام المحكمة."
        )
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = f"ما هو المبدأ القضائي المستفاد من حكم {court} المرفق؟"
        a = (
            f"أرست **{court}** في هذا الحكم المتعلق بـ ({topic}) مبدأً قضائياً هاماً يتلخص في:\n\n"
            + "\n".join(f"- {s}" for s in sentences[:3])
            + "\n\nويُعد هذا القضاء مرجعاً عملياً يُسترشد به عند تطبيق النصوص القانونية ذات الصلة على المنازعات المماثلة."
        )
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    title = f"{court} - {topic}"
    return {
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn(title, _clean_excerpt(rec["text"]), q)},
            {"role": "assistant", "content": a},
        ]
    }


def _synthesize_law_overview_example(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    law = str(rec.get("law_name") or "").strip()
    text = str(rec.get("text") or "").strip()
    if not law or not text:
        return []

    out: List[Dict[str, Any]] = []
    # Formal summary
    out.append(
        {
            "messages": [
                {"role": "system", "content": LEGAL_IRAC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_user_turn(law, text, f"لخّص لي هيكل ومحتوى {law}."),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"فيما يلي نظرة شاملة على هيكل **{law}** استناداً إلى السند المرفق:\n\n"
                        f"{text}\n\n"
                        f"إذا كنت تبحث عن حكم مادة بعينها أو مسألة محددة داخل {law}، اذكرها وسأشرح لك النص المنطبق بالتفصيل."
                    ),
                },
            ]
        }
    )
    # Colloquial summary
    out.append(
        {
            "messages": [
                {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_user_turn(law, text, f"لخصلي {law} ببساطة"),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"ده ملخص سريع لهيكل **{law}** والأبواب الرئيسية اللي بيتكون منها:\n\n"
                        f"{text}\n\n"
                        f"قولي أي موضوع أو مادة جوه القانون ده عايز تفهمها أكتر وأنا أشرحهالك بالتفصيل."
                    ),
                },
            ]
        }
    )
    return out


def _build_anti_hallucination_and_chat_examples(
    sample_records: Sequence[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Generate honest refusal, anti-hallucination, identity, and greeting examples."""
    examples: List[Dict[str, Any]] = []

    # 1. Identity & greetings (natural persona baked into weights)
    identity_pairs = [
        (
            "انت مين وبتعمل ايه؟",
            "أهلاً بك! أنا **مستشارَك (MostasharQ)**، مساعدك القانوني الذكي المتخصص في القانون المصري. "
            "أقدر أساعدك في فهم القوانين المصرية (زي العمل والعقوبات والأحوال الشخصية والتأمينات والدستور)، "
            "الاستشهاد بأحكام محكمة النقض، وتحليل العقود والمستندات القانونية. قولي سؤالك وإيه اللي محتاج مساعدة فيه؟",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "من أنت وما هي خدماتك؟",
            "أنا **مستشارَك (MostasharQ)**، مستشار قانوني ذكي متخصص في التشريعات والقضاء المصري. "
            "أساعدك في تفسير النصوص القانونية، عرض السوابق القضائية لمحكمة النقض والمحكمة الدستورية العليا، "
            "وتحليل العقود والمستندات القانونية بدقة ووضوح. كيف يمكنني مساعدتك اليوم؟",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        (
            "السلام عليكم ازيك",
            "وعليكم السلام وأهلاً وسهلاً بك! أنا **مستشارَك**، تحت أمرك في أي سؤال يخص القانون المصري أو العقود أو حقوقك القانونية. اتفضل اسأل!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "شكراً جداً على المساعدة",
            "العفو تحت أمرك في أي وقت! لو عندك أي سؤال قانوني تاني أو حابب توضيح لأي نقطة، أنا موجود دايماً.",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
    ]
    for q, a, sp in identity_pairs:
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": sp},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        )

    # 2. Out-of-scope refusals
    oos_pairs = [
        (
            "قولي طريقة عمل الملوخية بالجمبري",
            "آسف جداً، أنا **مستشارَك** — مساعد قانوني متخصص في القانون المصري والعقود بس، ومقدرش أساعد في وصفات الأكل. لو عندك أي سؤال قانوني اتفضل اسألني!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "اكتب لي كود بايثون لعمل موقع ويب",
            "عذراً، تخصصي حصرياً في القانون المصري والمسائل القانونية والتعاقدية، ولا أقدم خدمات برمجية. يسعدني مساعدتك في أي استفسار قانوني.",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        (
            "نتيجة ماتش الأهلي والزمالك النهارده كام؟",
            "أنا متخصص في القانون المصري فقط ومقدرش أتابع نتائج المباريات. لو عندك أي سؤال قانوني أو استشارة تخص عقد أو حقك، أنا معاك!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
    ]
    for q, a, sp in oos_pairs:
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": sp},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        )

    # 3. Anti-hallucination: mismatched context -> honest refusal to fabricate articles
    unrelated_questions = [
        "ما هي عقوبة الاتجار بالعملة الأجنبية وفق قانون البنك المركزي؟",
        "ما هي شروط تأسيس شركة ذات مسؤولية محدودة في قانون الشركات 159 لسنة 1981؟",
        "ما هي نسبة ضريبة القيمة المضافة على الخدمات الهندسية؟",
        "ما هي إجراءات تسجيل علامة تجارية دولية في جنيف؟",
        "ما هي شروط الهجرة والإقامة الدائمة في كندا؟",
        "إيه شروط قرض التمويل العقاري في البنك الأهلي؟",
    ]
    for q in unrelated_questions:
        if not sample_records:
            break
        rec = rng.choice(sample_records)
        ref = _format_ref(rec)
        # Formal anti-hallucination
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": LEGAL_IRAC_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": _build_user_turn(ref, _clean_excerpt(rec["text"], 500), q),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"السند القانوني المرفق يتعلق بـ **{ref}**، ولا يتضمن نصاً مباشراً يجيب عن سؤالك حول «{q}». "
                            "حرصاً على الدقة القانونية وعدم اختلاق مواد أو أرقام غير موثقة، يرجى إرفاق النص القانوني المختص "
                            "أو تفعيل البحث للوصول إلى التشريع المنطبق بدقة."
                        ),
                    },
                ]
            }
        )
        # Colloquial anti-hallucination
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": _build_user_turn(ref, _clean_excerpt(rec["text"], 500), q),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"بصراحة السند المرفق هنا بيتكلم عن **{ref}** ومفهوش نص مباشر يجاوب على سؤالك بالظبط. "
                            "مش هقدر أخمن أو أخترعلك رقم مادة مش موجود في السند — لو تقدر توضحلي تفاصيل أكتر أو تفعّل البحث هجيبلك النص الصح بدقة."
                        ),
                    },
                ]
            }
        )

    # 4. Empty context -> honest response
    for q in (
        "ما هي شروط رفع دعوى صحة التوقيع؟",
        "عايز أعرف إجراءات الشهر العقاري لتسجيل شقة بالتفصيل",
    ):
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "السند القانوني المرفق:\nلا توجد نصوص قانونية أو أحكام مرفقة مطابقة لهذا السؤال في قاعدة البيانات الحالية.\n\n"
                            f"سؤال المستخدم:\n{q}"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "حالياً مفيش نص قانوني مرفق عندي في السند بخصوص السؤال ده، وعشان أكون دقيق معاك مش هخترع أرقام مواد من غير سند. "
                            "تقدر تفعّل البحث الخارجي أو ترفع المستند/العقد اللي يخص حالتك عشان أديك إجابة دقيقة وموثقة."
                        ),
                    },
                ]
            }
        )

    return examples


def validate_example(example: Dict[str, Any]) -> bool:
    """Validate ChatML structure, alternating roles, length, and absence of rigid template leaks."""
    msgs = example.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return False
    if msgs[0].get("role") != "system" or not str(msgs[0].get("content", "")).strip():
        return False

    total_chars = len(msgs[0]["content"])
    expected_role = "user"
    for msg in msgs[1:]:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role != expected_role or not content:
            return False
        if role == "assistant":
            if any(bad in content for bad in FORBIDDEN_TEMPLATE_MARKERS):
                return False
        total_chars += len(content)
        expected_role = "assistant" if expected_role == "user" else "user"

    if msgs[-1].get("role") != "assistant":
        return False
    return total_chars <= 4200


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    max_examples: int = 2200,
    eval_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, int]:
    """Generate, deduplicate, validate, and split train/eval JSONL files."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict[str, Any]] = []
    for jsonl_path in sorted(input_dir.glob("*.jsonl")):
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_records.append(json.loads(line))

    overviews = [r for r in all_records if r.get("article_number") == "ملخص وهيكل القانون"]
    public_cases = [r for r in all_records if r.get("source_type") == "public_case"]
    articles = [
        r
        for r in all_records
        if r.get("source_type") in ("constitution", "statute")
        and r.get("article_number") != "ملخص وهيكل القانون"
    ]

    rng.shuffle(articles)
    rng.shuffle(public_cases)

    raw_examples: List[Dict[str, Any]] = []

    # 1. Law overviews (all)
    for rec in overviews:
        raw_examples.extend(_synthesize_law_overview_example(rec))

    # 2. Real court cases (all valid)
    for rec in public_cases:
        ex = _synthesize_public_case_example(rec, rng)
        if ex:
            raw_examples.append(ex)

    # 3. Anti-hallucination, identity, greetings, OOS
    raw_examples.extend(_build_anti_hallucination_and_chat_examples(articles[:50], rng))

    # 4. Formal, Colloquial, and Multi-Turn grounded article examples
    remaining_budget = max(0, max_examples - len(raw_examples))
    formal_target = int(remaining_budget * 0.45)
    colloq_target = int(remaining_budget * 0.37)
    multi_target = remaining_budget - formal_target - colloq_target

    formal_count = colloq_count = multi_count = 0
    for rec in articles:
        if formal_count < formal_target:
            ex = _synthesize_formal_explanation(rec, rng)
            if ex:
                raw_examples.append(ex)
                formal_count += 1
                continue
        if colloq_count < colloq_target:
            ex = _synthesize_colloquial_explanation(rec, rng)
            if ex:
                raw_examples.append(ex)
                colloq_count += 1
                continue
        if multi_count < multi_target:
            ex = _synthesize_multiturn_chat(rec, rng)
            if ex:
                raw_examples.append(ex)
                multi_count += 1
                continue
        if formal_count >= formal_target and colloq_count >= colloq_target and multi_count >= multi_target:
            break

    # Deduplicate and validate
    seen_hashes = set()
    valid_examples: List[Dict[str, Any]] = []
    for ex in raw_examples:
        if not validate_example(ex):
            continue
        key = hashlib.md5(json.dumps(ex, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if key in seen_hashes:
            continue
        seen_hashes.add(key)
        valid_examples.append(ex)

    rng.shuffle(valid_examples)
    eval_size = max(1, int(len(valid_examples) * eval_ratio)) if len(valid_examples) > 1 else 0
    eval_set = valid_examples[:eval_size]
    train_set = valid_examples[eval_size:]

    train_path = output_dir / "train.jsonl"
    eval_path = output_dir / "eval.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for ex in train_set:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as fh:
        for ex in eval_set:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    stats = {
        "total": len(valid_examples),
        "train": len(train_set),
        "eval": len(eval_set),
        "overviews": len(overviews) * 2,
        "public_cases": len(public_cases),
    }
    logger.info(
        "Built fine-tuning dataset: total=%d (train=%d, eval=%d) -> %s",
        stats["total"],
        stats["train"],
        stats["eval"],
        output_dir,
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Qwen2.5-3B fine-tuning JSONL dataset.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/finetune"))
    parser.add_argument("--max-examples", type=int, default=2200)
    parser.add_argument("--eval-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_examples=args.max_examples,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a diverse, grounded, anti-boilerplate SFT dataset for MostasharQ.

Supports Qwen2.5-3B-Instruct and Gemma 3 4B (`unsloth/gemma-3-4b-it`) via standard
OpenAI/ChatML `messages` JSONL format compatible with Unsloth, TRL SFTTrainer,
LLaMA-Factory, Axolotl, and Hugging Face Datasets.

Outputs:
  - data/finetune/train.jsonl (default 90%)
  - data/finetune/eval.jsonl  (default 10%)

Case categories included:
  1. formal_explanation     — Varied formal MSA statutory explanations
  2. colloquial_explanation — Varied natural Egyptian Arabic explanations
  3. penalty_sanction       — Exact punishments, fines, and legal sanctions
  4. exception_condition    — Exceptions, provisos, conditions, and restrictions
  5. deadlines_numbers      — Faithful extraction of exact numbers, dates, and amounts
  6. multi_doc_distractor   — Multi-citation RAG (1 relevant + 1-2 distractor citations)
  7. multi_doc_synthesis    — Comparing / combining 2 articles from the same law
  8. multiturn_followup     — Realistic 2-turn and 3-turn follow-up conversations
  9. public_case            — Court of Cassation & Supreme Constitutional Court rulings
 10. law_overview           — High-level structure summaries of Egyptian laws
 11. anti_hallucination     — Mismatched context, empty context, false-premise & partial traps
 12. identity_and_oos       — Natural persona, greetings, thanks, and out-of-scope refusals

Usage:
    python scripts/build_finetune_dataset.py --input-dir data/processed --output-dir data/finetune
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import logging
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import (  # noqa: E402
    EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
    LEGAL_IRAC_SYSTEM_PROMPT,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("build_finetune_dataset")

# --- Linguistic & legal signal matchers ---

PENALTY_RE = re.compile(
    r"(يعاقب|الحبس|السجن|الإعدام|غرامة|الغرامة|المؤبد|المشدد|بالتعويض|تعويض|جزاء|يُعاقب|معاقب)"
)
EXCEPTION_RE = re.compile(
    r"(إلا إذا|مع ذلك|ومع ذلك|باستثناء|ما لم|على أنه|بشرط|في غير الأحوال|إلا في|لا يسري)"
)
CONDITION_RE = re.compile(r"(إذا|متى|كل من|يجب|يلتزم|يشترط|لا يجوز|يتعين|على كل)")
NUMBER_DEADLINE_RE = re.compile(
    r"(\d+\s*(?:يوم|أيام|يوماً|يوما|شهر|أشهر|شهور|شهراً|سنة|سنوات|سنتين|سنه|عام|أعوام|عامين|"
    r"جنيه|جنيهاً|جنيها|ألف|مليون|%|في المائة|بالمئة|بالمية|ساعة|ساعات))"
)

FORBIDDEN_TEMPLATE_MARKERS = ("[الموضوع]", "[الحكم القانوني]", "[تطبيق الحكم]", "**الوقائع:**")

# --- Varied prompt & phrasing pools (eliminates repetitive boilerplate) ---

FORMAL_QUESTION_TEMPLATES = (
    "اشرح لي مضمون {ref} بشكل واضح ومفصّل.",
    "ما هو الحكم القانوني الوارد في {ref}؟",
    "ما الذي تنص عليه {ref} وما آثارها القانونية؟",
    "وضّح لي القاعدة القانونية في {ref} وشروط تطبيقها.",
    "كيف تعامل المشرّع المصري مع المسألة الواردة في {ref}؟",
    "أريد تفسيراً قانونياً مبسطاً ودقيقاً لنص {ref}.",
    "ما الالتزامات أو الحقوق المستفادة مباشرةً من {ref}؟",
    "لخّص القاعدة الأساسية في {ref} مع بيان أبرز تفاصيلها.",
)

FORMAL_OPENINGS = (
    "تنص **{ref}** على أن {lead}",
    "تقرر **{ref}** حكماً قانونياً واضحاً مفاده أن {lead}",
    "وفقاً للسند المرفق، تضع **{ref}** القاعدة التالية: {lead}",
    "يبيّن نص **{ref}** أن {lead}",
    "بحسب ما ورد في **{ref}**: {lead}",
    "جاءت **{ref}** لتنظم هذه المسألة بأن {lead}",
)

FORMAL_DETAIL_HEADERS = (
    "وتتضمن المادة أيضاً الضوابط التالية:",
    "وتُفصّل الفقرات اللاحقة ذلك على النحو الآتي:",
    "ومن أبرز ما أضافه النص:",
    "كما يبيّن النص التفصيلات الآتية:",
    "ويستكمل النص الحكم بالنقاط التالية:",
)

FORMAL_CLOSINGS = (
    "ويُطبق هذا الحكم في ضوء عباراته الصريحة دون توسع في التفسير.",
    "عند الاستناد إلى هذا النص، يلزم التحقق من توافر الوقائع والمستندات المثبتة لشروطه.",
    "وتبقى العبرة بتطبيق النص على وقائع الحالة محل البحث وفقاً لألفاظه الدقيقة.",
    "وينبغي مراعاة قراءة هذه المادة في سياق باقي أحكام ذات القانون عند التطبيق العملي.",
)

COLLOQUIAL_QUESTION_TEMPLATES = (
    "ممكن تشرحلي {ref} بالعامية المصرية البسيطة؟",
    "إيه معنى {ref} ببساطة وإزاي بتتطبق في الواقع؟",
    "فهمني {ref} كأني مش محامي، إيه اللي المفروض أعرفه منها؟",
    "إيه اللي بتقوله {ref} بالظبط وبشكل عملي؟",
    "لو حد سألك يعني إيه {ref}، هترد عليه تقول إيه؟",
    "يا مستشارك، اختصرلي {ref} بالمصري من غير تعقيد.",
    "أفهم إيه من {ref} لو هطبقها على موضوع حقيقي؟",
    "اشرحلي {ref} خطوة بخطوة بطريقة سهلة.",
)

COLLOQUIAL_OPENINGS = (
    "ببساطة، **{ref}** بتقول إن {lead}",
    "الموضوع في **{ref}** واضح: {lead}",
    "على حسب النص المرفق، **{ref}** بتنظم النقطة دي كده: {lead}",
    "لو هنشرح **{ref}** من غير كلام قانوني تقيل، فخلاصتها إن {lead}",
    "الفكرة الأساسية في **{ref}** هي إن {lead}",
    "القانون في **{ref}** بيحسمها وبيقول إن {lead}",
)

COLLOQUIAL_DETAIL_HEADERS = (
    "والتفاصيل اللي تهمك كمان:",
    "وعشان الصورة تكمل، المادة بتضيف إن:",
    "كمان خد بالك من النقط دي في النص:",
    "وتكملة الكلام في المادة:",
)

COLLOQUIAL_CLOSINGS = (
    "لو عندك موقف عملي مرتبط بالكلام ده، احكيلي التفاصيل وأساعدك تطبقها عليه.",
    "أهم حاجة لو هتتحرك رسمياً إنك توثق كل خطوة بمستندات واضحة.",
    "المهم تلتزم بحرفية الشروط اللي في المادة عشان متفقدش حقك أو تتعرض لمخالفة.",
    "لو في كلمة أو جزئية لسه مش واضحة، اسألني عليها وهبسطهالك أكتر.",
)

PENALTY_FORMAL_QUESTIONS = (
    "ما العقوبة أو الجزاء القانوني المنصوص عليه في {ref}؟",
    "كيف يعاقب القانون المصري على المخالفة الواردة في {ref}؟",
    "هل تتضمن {ref} عقوبة بالحبس أو السجن أو الغرامة؟ وما مداها؟",
    "بيّن الجزاء المترتب على مخالفة {ref}.",
)

PENALTY_COLLOQ_QUESTIONS = (
    "إيه العقوبة اللي في {ref} بالظبط؟",
    "لو حد خالف {ref}، بيتعاقب بإيه؟",
    "في حبس أو غرامة في {ref}؟ قولي من النص.",
    "المادة دي بتدي جزاء إيه لو الموضوع حصل؟",
)

EXCEPTION_FORMAL_QUESTIONS = (
    "هل توجد استثناءات أو شروط خاصة في {ref}؟",
    "ما القيود والاستثناءات الواردة في نص {ref}؟",
    "متى لا تنطبق القاعدة العامة في {ref} أو متى يتقيد تطبيقها؟",
)

EXCEPTION_COLLOQ_QUESTIONS = (
    "في أي استثناء أو شرط مهم في {ref}؟",
    "امتى الكلام اللي في {ref} بيتغير أو مش بيتطبق؟",
    "إيه اللي لازم آخد بالي منه كاستثناء في {ref}؟",
)

NUMBER_FORMAL_QUESTIONS = (
    "ما المدد أو المبالغ أو النسب الرقمية المحددة في {ref}؟",
    "اذكر بدقة الأرقام أو المهل الواردة في نص {ref}.",
    "ما المدة أو القيمة المنصوص عليها صراحةً في {ref}؟",
)

NUMBER_COLLOQ_QUESTIONS = (
    "في أي أرقام أو مدد أو مبالغ محددة في {ref}؟",
    "المهلة أو النسبة كام بالظبط حسب {ref}؟",
    "قولي الأرقام والمدد اللي في {ref} زي ما هي من غير تقريب.",
)

CASE_FORMAL_QUESTIONS = (
    "ما هو المبدأ القانوني المستفاد من حكم {court} المرفق؟",
    "لخّص ما قررته {court} في هذا الحكم وأثره القضائي.",
    "كيف حسمت {court} النزاع الموضح في السند المرفق؟",
)

CASE_COLLOQ_QUESTIONS = (
    "اشرحلي بالعامية المصرية إيه اللي قررته {court} في الحكم ده؟",
    "يعني إيه الكلام اللي قالته {court} في الحكم المرفق؟",
    "خلاصة حكم {court} ده تفيدني بإيه عملياً؟",
)


# --- Helpers ---

def _clean_excerpt(text: str, max_chars: int = 900) -> str:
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


def _extract_key_sentences(body: str, max_sentences: int = 5) -> List[str]:
    clean = re.sub(
        r"^(?:ال)?مادة\s*\(?\s*\d+(?:\s*مكرر(?:\s*[أبجدهوز])?)?\s*\)?\s*[:\-–]?\s*",
        "",
        body,
    ).strip()
    parts = re.split(r"(?<=[.؟؛\n])\s+", clean)
    sentences = [p.strip() for p in parts if len(p.strip()) >= 16]
    return sentences[:max_sentences] if sentences else ([clean] if clean else [])


def _matching_sentences(body: str, pattern: re.Pattern[str], max_sentences: int = 3) -> List[str]:
    sentences = _extract_key_sentences(body, max_sentences=10)
    hits = [s for s in sentences if pattern.search(s)]
    return hits[:max_sentences]


def _build_user_turn_multi(citations: Sequence[Tuple[str, str]], question: str) -> str:
    blocks = []
    for idx, (title, text) in enumerate(citations, start=1):
        blocks.append(f"[سند {idx} | {title}]\n{text}")
    joined = "\n\n".join(blocks)
    return f"السند القانوني المرفق:\n{joined}\n\nسؤال المستخدم:\n{question}"


def _build_user_turn(context_title: str, context_text: str, question: str) -> str:
    return _build_user_turn_multi([(context_title, context_text)], question)


def _source_group_key(rec: Dict[str, Any]) -> str:
    law = str(rec.get("law_name") or rec.get("court_name") or "unknown").strip()
    art = str(rec.get("article_number") or rec.get("topic") or "").strip()
    return f"{rec.get('source_type', 'doc')}::{law}::{art}"


def _wrap(
    messages: List[Dict[str, str]],
    category: str,
    group_key: str,
) -> Dict[str, Any]:
    return {
        "messages": messages,
        "_meta": {"category": category, "group": group_key},
    }


# --- Generators for each diverse case type ---

def _gen_formal_explanation(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 85 or len(body) > 1600:
        return None

    ref = _format_ref(rec)
    sentences = _extract_key_sentences(body, max_sentences=5)
    if not sentences:
        return None

    lead = sentences[0]
    details = sentences[1:]
    paragraphs: List[str] = [rng.choice(FORMAL_OPENINGS).format(ref=ref, lead=lead)]
    if details:
        if rng.random() < 0.65:
            header = rng.choice(FORMAL_DETAIL_HEADERS)
            paragraphs.append(header + "\n" + "\n".join(f"- {s}" for s in details[:3]))
        else:
            paragraphs.append(" ".join(details[:3]))

    notes: List[str] = []
    if EXCEPTION_RE.search(body):
        notes.append("يتضمن النص قيداً أو استثناءً يجب التحقق من انطباقه قبل إعمال القاعدة العامة.")
    if PENALTY_RE.search(body):
        notes.append("رتّب النص أثراً قانونياً أو جزاءً صريحاً عند المخالفة وفق الحدود الواردة فيه.")
    if CONDITION_RE.search(body) and not notes:
        notes.append("يلزم تحقق الشروط المذكورة في المتن لإعمال هذا الحكم.")
    if notes and rng.random() < 0.6:
        paragraphs.append("**ملاحظة تطبيقية:** " + " ".join(notes))
    elif rng.random() < 0.55:
        paragraphs.append(rng.choice(FORMAL_CLOSINGS))

    question = rng.choice(FORMAL_QUESTION_TEMPLATES).format(ref=ref)
    user_msg = _build_user_turn(ref, _clean_excerpt(rec["text"]), question)
    return _wrap(
        [
            {"role": "system", "content": LEGAL_IRAC_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "\n\n".join(paragraphs)},
        ],
        category="formal_explanation",
        group_key=_source_group_key(rec),
    )


def _gen_colloquial_explanation(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 85 or len(body) > 1500:
        return None

    ref = _format_ref(rec)
    sentences = _extract_key_sentences(body, max_sentences=4)
    if not sentences:
        return None

    lead = sentences[0]
    rest = sentences[1:]
    parts: List[str] = [rng.choice(COLLOQUIAL_OPENINGS).format(ref=ref, lead=lead)]
    if rest:
        if rng.random() < 0.6:
            header = rng.choice(COLLOQUIAL_DETAIL_HEADERS)
            parts.append(header + "\n" + "\n".join(f"- {s}" for s in rest[:3]))
        else:
            parts.append(" ".join(rest[:2]))

    if PENALTY_RE.search(body) and rng.random() < 0.5:
        parts.append("خلي بالك إن النص هنا فيه عقوبة أو جزاء واضح للمخالف، فالأحسن تلتزم بالضوابط أو تثبت حقك بالمستندات.")
    elif EXCEPTION_RE.search(body) and rng.random() < 0.5:
        parts.append("انتبه إن في استثناء أو شرط جوه المادة نفسها، فلازم تشوف حالتك ماشية مع القاعدة ولا الاستثناء.")
    elif rng.random() < 0.65:
        parts.append(rng.choice(COLLOQUIAL_CLOSINGS))

    question = rng.choice(COLLOQUIAL_QUESTION_TEMPLATES).format(ref=ref)
    user_msg = _build_user_turn(ref, _clean_excerpt(rec["text"]), question)
    return _wrap(
        [
            {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "\n\n".join(parts)},
        ],
        category="colloquial_explanation",
        group_key=_source_group_key(rec),
    )


def _gen_penalty_case(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 70 or len(body) > 1500 or not PENALTY_RE.search(body):
        return None
    hits = _matching_sentences(body, PENALTY_RE, max_sentences=3)
    if not hits:
        return None

    ref = _format_ref(rec)
    colloq = rng.random() < 0.5
    if colloq:
        q = rng.choice(PENALTY_COLLOQ_QUESTIONS).format(ref=ref)
        a = (
            f"على حسب **{ref}**، العقوبة أو الجزاء اللي النص بيحدده هو:\n\n"
            + "\n".join(f"- {h}" for h in hits)
            + "\n\nالرقم أو نوع العقوبة ده من النص المرفق مباشرةً، وبيختلف التطبيق الفعلي حسب ظروف الواقعة وتكييف المحكمة ليها."
        )
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = rng.choice(PENALTY_FORMAL_QUESTIONS).format(ref=ref)
        a = (
            f"وفقاً لصريح نص **{ref}**، يتمثل الجزاء القانوني المقرر فيما يلي:\n\n"
            + "\n".join(f"- {h}" for h in hits)
            + "\n\nوتلتزم المحكمة عند توقيع الجزاء بالحدود الواردة في النص دون زيادة أو نقصان إلا بمسوغ قانوني."
        )
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    return _wrap(
        [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn(ref, _clean_excerpt(rec["text"]), q)},
            {"role": "assistant", "content": a},
        ],
        category="penalty_sanction",
        group_key=_source_group_key(rec),
    )


def _gen_exception_case(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 85 or len(body) > 1500 or not EXCEPTION_RE.search(body):
        return None
    hits = _matching_sentences(body, EXCEPTION_RE, max_sentences=3)
    if not hits:
        return None

    ref = _format_ref(rec)
    colloq = rng.random() < 0.5
    if colloq:
        q = rng.choice(EXCEPTION_COLLOQ_QUESTIONS).format(ref=ref)
        a = (
            f"أيوة، **{ref}** فيها شرط أو استثناء مهم لازم تاخد بالك منه:\n\n"
            + "\n".join(f"- {h}" for h in hits)
            + "\n\nيعني مينفعش نطبّق القاعدة العامة وخلاص من غير ما نتأكد الأول هل حالتك داخلة في الاستثناء ده ولا لأ."
        )
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = rng.choice(EXCEPTION_FORMAL_QUESTIONS).format(ref=ref)
        a = (
            f"يُستفاد من نص **{ref}** ورود القيد أو الاستثناء التالي:\n\n"
            + "\n".join(f"- {h}" for h in hits)
            + "\n\nويتعين التحقق من تحقق هذا الاستثناء أو عدمه قبل إنزال القاعدة العامة على الواقعة محل البحث."
        )
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    return _wrap(
        [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn(ref, _clean_excerpt(rec["text"]), q)},
            {"role": "assistant", "content": a},
        ],
        category="exception_condition",
        group_key=_source_group_key(rec),
    )


def _gen_number_deadline_case(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 60 or len(body) > 1500:
        return None
    matches = NUMBER_DEADLINE_RE.findall(body)
    if not matches:
        return None
    hits = _matching_sentences(body, NUMBER_DEADLINE_RE, max_sentences=3)
    if not hits:
        return None

    ref = _format_ref(rec)
    unique_nums = list(dict.fromkeys(m.strip() for m in matches))[:5]
    num_summary = "، ".join(f"**{n}**" for n in unique_nums)
    colloq = rng.random() < 0.5
    if colloq:
        q = rng.choice(NUMBER_COLLOQ_QUESTIONS).format(ref=ref)
        a = (
            f"الأرقام/المدد المذكورة حرفياً في **{ref}** هي: {num_summary}.\n\n"
            f"والسياق الكامل ليها في النص:\n"
            + "\n".join(f"- {h}" for h in hits)
        )
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = rng.choice(NUMBER_FORMAL_QUESTIONS).format(ref=ref)
        a = (
            f"حدد نص **{ref}** صراحةً القيم والمدد التالية: {num_summary}.\n\n"
            f"وذلك على النحو الوارد في المتن:\n"
            + "\n".join(f"- {h}" for h in hits)
        )
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    return _wrap(
        [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn(ref, _clean_excerpt(rec["text"]), q)},
            {"role": "assistant", "content": a},
        ],
        category="deadlines_numbers",
        group_key=_source_group_key(rec),
    )


def _gen_multi_doc_distractor(
    target: Dict[str, Any],
    distractors: Sequence[Dict[str, Any]],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """Realistic RAG prompt with 2-3 citations where only 1 directly answers the question."""
    body = _strip_bracket_header(str(target.get("text", "")))
    if len(body) < 85 or len(body) > 1200:
        return None
    sentences = _extract_key_sentences(body, max_sentences=3)
    if not sentences:
        return None

    target_ref = _format_ref(target)
    chosen_distractors = [
        d for d in distractors
        if _source_group_key(d) != _source_group_key(target) and len(_strip_bracket_header(str(d.get("text", "")))) >= 60
    ]
    if not chosen_distractors:
        return None

    n_dist = 2 if len(chosen_distractors) >= 2 and rng.random() < 0.55 else 1
    picked = rng.sample(chosen_distractors, k=n_dist)
    slots: List[Tuple[str, str, bool]] = [(target_ref, _clean_excerpt(target["text"], 620), True)]
    for d in picked:
        slots.append((_format_ref(d), _clean_excerpt(d["text"], 520), False))
    rng.shuffle(slots)

    target_idx = next(i for i, s in enumerate(slots, start=1) if s[2])
    citations = [(t, txt) for t, txt, _ in slots]

    colloq = rng.random() < 0.55
    if colloq:
        q = f"من الأسانيد المرفقة دي، أنهي نص اللي يخص {target_ref} وبيقول إيه بالظبط؟"
        a = (
            f"السند اللي يهمك هنا هو **[سند {target_idx} | {target_ref}]** — باقي الأسانيد المرفقة بتتكلم عن مواد تانية مختلفة.\n\n"
            f"وخلاصة **{target_ref}** هي إن {sentences[0]}"
        )
        if len(sentences) > 1:
            a += f"\n\nوكمان بتوضح إن {sentences[1]}"
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = f"أي الأسانيد المرفقة يتناول {target_ref}؟ وما الحكم القانوني الوارد فيه؟"
        a = (
            f"النص المختص من بين الأسانيد المرفقة هو **[سند {target_idx} | {target_ref}]**، "
            f"بينما تتناول بقية الأسانيد أحكاماً أخرى غير محل السؤال.\n\n"
            f"ومفاد **{target_ref}** أن {sentences[0]}"
        )
        if len(sentences) > 1:
            a += f"\n\nوتضيف المادة: {sentences[1]}"
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    return _wrap(
        [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn_multi(citations, q)},
            {"role": "assistant", "content": a},
        ],
        category="multi_doc_distractor",
        group_key=_source_group_key(target),
    )


def _gen_multi_doc_synthesis(
    rec_a: Dict[str, Any],
    rec_b: Dict[str, Any],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """Combine/compare two articles from the same law."""
    body_a = _strip_bracket_header(str(rec_a.get("text", "")))
    body_b = _strip_bracket_header(str(rec_b.get("text", "")))
    if not (70 <= len(body_a) <= 950 and 70 <= len(body_b) <= 950):
        return None
    sa = _extract_key_sentences(body_a, max_sentences=2)
    sb = _extract_key_sentences(body_b, max_sentences=2)
    if not sa or not sb:
        return None

    ref_a = _format_ref(rec_a)
    ref_b = _format_ref(rec_b)
    law = str(rec_a.get("law_name") or "القانون المصري").strip()
    citations = [
        (ref_a, _clean_excerpt(rec_a["text"], 620)),
        (ref_b, _clean_excerpt(rec_b["text"], 620)),
    ]

    colloq = rng.random() < 0.5
    if colloq:
        q = f"ممكن تلخصلي الفرق أو العلاقة بين {ref_a} و{ref_b} ببساطة؟"
        a = (
            f"الاتنين من **{law}**، وكل واحدة بتركز على نقطة معينة:\n\n"
            f"- **{ref_a}:** بتتكلم عن إن {sa[0]}\n"
            f"- **{ref_b}:** بتوضح إن {sb[0]}\n\n"
            f"فلو بتبص على الموضوع من ناحية عملية، مهم تقرا النصين مع بعض عشان الصورة القانونية تبقى كاملة."
        )
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = f"وضّح مضمون كل من {ref_a} و{ref_b} وكيف يتكاملان وفق السندين المرفقين."
        a = (
            f"في ضوء السندين المرفقين من **{law}**:\n\n"
            f"1. **{ref_a}:** تقرر أن {sa[0]}\n"
            f"2. **{ref_b}:** تنص على أن {sb[0]}\n\n"
            f"ويُراعى عند التطبيق الجمع بين أحكام النصين دون اقتطاع أحدهما من سياق القانون."
        )
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    return _wrap(
        [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn_multi(citations, q)},
            {"role": "assistant", "content": a},
        ],
        category="multi_doc_synthesis",
        group_key=f"pair::{_source_group_key(rec_a)}::{_source_group_key(rec_b)}",
    )


def _gen_multiturn_chat(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    """Build realistic 2-turn and 3-turn conversations."""
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 110 or len(body) > 1300:
        return None
    sentences = _extract_key_sentences(body, max_sentences=4)
    if len(sentences) < 2:
        return None

    ref = _format_ref(rec)
    has_pen = bool(PENALTY_RE.search(body))
    has_exc = bool(EXCEPTION_RE.search(body))
    has_num = bool(NUMBER_DEADLINE_RE.search(body))

    q1 = rng.choice([
        f"إيه اللي بتنص عليه {ref}؟",
        f"ممكن توضحلي {ref} باختصار؟",
        f"اشرحلي {ref} لو سمحت.",
    ])
    a1 = (
        f"بحسب السند المرفق، **{ref}** بتقول إن {sentences[0]}\n\n"
        f"وكمان بتوضح إن {sentences[1]}"
    )

    followup_pool: List[Tuple[str, str]] = [
        (
            "طيب قولي الخلاصة في نقطتين بسرعة؟",
            f"الخلاصة العملية من **{ref}**:\n"
            f"- {sentences[0]}\n"
            f"- {sentences[1]}\n"
            f"ولو هتعتمد عليها في إجراء رسمي، خلّي المستندات اللي بتثبت كلامك جاهزة.",
        ),
        (
            "هل في عقوبة أو جزاء في المادة دي؟",
            (
                f"أيوة، النص هنا بيتضمن جزاء أو عقوبة صريحة: {(_matching_sentences(body, PENALTY_RE, 1) or [sentences[-1]])[0]}"
                if has_pen
                else f"لأ، النص المرفق من **{ref}** مش بيذكر عقوبة جنائية أو غرامة مباشرة في الفقرة دي — دوره إنه ينظم القاعدة: {sentences[0]}"
            ),
        ),
        (
            "طب هل في استثناء أو شرط مهم آخد بالي منه؟",
            (
                f"أيوة، في **{ref}** مهم تركز على الشرط/الاستثناء ده: {(_matching_sentences(body, EXCEPTION_RE, 1) or [sentences[-1]])[0]}"
                if has_exc
                else f"النص المرفق من **{ref}** بيحط القاعدة مباشرة من غير استثناءات إضافية ظاهرة في نفس الفقرة."
            ),
        ),
    ]
    if has_num:
        num_hit = _matching_sentences(body, NUMBER_DEADLINE_RE, 1)
        if num_hit:
            followup_pool.append(
                (
                    "المدة أو الرقم كام بالظبط من النص؟",
                    f"حسب النص الحرفي لـ **{ref}**: {num_hit[0]}",
                )
            )

    q2, a2 = rng.choice(followup_pool)
    msgs = [
        {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_turn(ref, _clean_excerpt(rec["text"], 850), q1)},
        {"role": "assistant", "content": a1},
        {"role": "user", "content": q2},
        {"role": "assistant", "content": a2},
    ]

    # Add a natural 3rd turn ~40% of the time
    if rng.random() < 0.40:
        msgs.append({"role": "user", "content": "تمام، لو هبدأ أعمل إجراء رسمي أبدأ بإيه؟"})
        msgs.append(
            {
                "role": "assistant",
                "content": (
                    f"ابدأ دايماً بتجميع المستندات اللي تثبت انطباق **{ref}** على حالتك (عقود، محاضر، مراسلات، أو إثبات تواريخ)، "
                    "ولو الموضوع فيه نزاع أو مبلغ كبير، راجع محامي متخصص قبل ما ترفع أي إجراء رسمي."
                ),
            }
        )

    return _wrap(msgs, category="multiturn_followup", group_key=_source_group_key(rec))


def _gen_public_case(rec: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    body = _strip_bracket_header(str(rec.get("text", "")))
    if len(body) < 100 or len(body) > 1600:
        return None

    court = str(rec.get("court_name") or "محكمة النقض المصرية").strip()
    topic = str(rec.get("topic") or "مبدأ قضائي").strip()
    sentences = _extract_key_sentences(body, max_sentences=4)
    if not sentences:
        return None

    if rng.random() < 0.5:
        q = rng.choice(CASE_COLLOQ_QUESTIONS).format(court=court)
        a = (
            f"في الحكم ده من **{court}** (بخصوص: {topic})، المحكمة وصلت للنقط دي:\n\n"
            + "\n".join(f"- {s}" for s in sentences[:3])
            + "\n\nتقدر تستشهد بالمبدأ ده لو حالتك شبه الوقائع دي قدام القضاء."
        )
        sys_p = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
    else:
        q = rng.choice(CASE_FORMAL_QUESTIONS).format(court=court)
        a = (
            f"أرست **{court}** في هذا الحكم (موضوعه: {topic}) المبدأ القضائي التالي:\n\n"
            + "\n".join(f"- {s}" for s in sentences[:3])
            + "\n\nويُعد هذا المبدأ مرجعاً يُسترشد به عند تطبيق النصوص ذات الصلة على المنازعات المماثلة."
        )
        sys_p = LEGAL_IRAC_SYSTEM_PROMPT

    return _wrap(
        [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": _build_user_turn(f"{court} - {topic}", _clean_excerpt(rec["text"]), q)},
            {"role": "assistant", "content": a},
        ],
        category="public_case",
        group_key=_source_group_key(rec),
    )


def _gen_law_overview(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    law = str(rec.get("law_name") or "").strip()
    text = str(rec.get("text") or "").strip()
    if not law or not text:
        return []
    gk = _source_group_key(rec)
    return [
        _wrap(
            [
                {"role": "system", "content": LEGAL_IRAC_SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_turn(law, text, f"لخّص لي هيكل ومحتوى {law}.")},
                {
                    "role": "assistant",
                    "content": (
                        f"فيما يلي هيكل **{law}** استناداً إلى السند المرفق:\n\n{text}\n\n"
                        f"اذكر أي مادة أو موضوع محدد داخل {law} وسأوضحه لك بدقة."
                    ),
                },
            ],
            category="law_overview",
            group_key=gk,
        ),
        _wrap(
            [
                {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_turn(law, text, f"لخصلي {law} ببساطة")},
                {
                    "role": "assistant",
                    "content": (
                        f"ده ملخص هيكل **{law}** وأبوابه الرئيسية:\n\n{text}\n\n"
                        f"قولي أي جزئية أو مادة عايز تفهمها أكتر."
                    ),
                },
            ],
            category="law_overview",
            group_key=gk,
        ),
    ]


def _build_anti_hallucination_examples(
    sample_records: Sequence[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Rich anti-hallucination suite: mismatched context, empty context, false-premise & partial."""
    examples: List[Dict[str, Any]] = []

    unrelated_questions = [
        "ما هي عقوبة الاتجار بالعملة الأجنبية وفق قانون البنك المركزي؟",
        "ما هي شروط تأسيس شركة ذات مسؤولية محدودة في قانون الشركات 159 لسنة 1981؟",
        "ما هي نسبة ضريبة القيمة المضافة على الخدمات الهندسية؟",
        "ما هي إجراءات تسجيل علامة تجارية دولية في جنيف؟",
        "ما هي شروط الهجرة والإقامة الدائمة في كندا؟",
        "إيه شروط قرض التمويل العقاري في البنك الأهلي؟",
        "هل يجوز الطعن على قرار إزالة مبنى مخالف بعد مرور 60 يوم؟",
        "ما هي رسوم تسجيل سيارة مستوردة في الجمارك المصرية؟",
        "عايز أعرف تفاصيل قانون الجرائم الإلكترونية 175 لسنة 2018 عن الابتزاز.",
        "ما هي مدة التقادم في شيكات الضمان حسب قانون التجارة؟",
        "إزاي أعمل توكيل رسمي عام في السفارة المصرية بالخارج؟",
        "ما هو الحد الأدنى للأجور في القطاع الخاص لسنة 2026؟",
        "هل يحق للزوجة استرداد قائمة المنقولات بدون محضر شرطة؟",
        "ما هي شروط الحصول على معاش تكافل وكرامة؟",
        "إيه عقوبة البناء على أرض زراعية في آخر تعديل؟",
    ]

    # 1. Mismatched context (formal + colloquial)
    for idx, q in enumerate(unrelated_questions):
        if not sample_records:
            break
        rec = sample_records[idx % len(sample_records)]
        ref = _format_ref(rec)
        excerpt = _clean_excerpt(rec["text"], 480)
        examples.append(
            _wrap(
                [
                    {"role": "system", "content": LEGAL_IRAC_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_turn(ref, excerpt, q)},
                    {
                        "role": "assistant",
                        "content": (
                            f"السند القانوني المرفق يختص بـ **{ref}**، ولا يتضمن نصاً مباشراً يجيب عن سؤالك حول «{q}». "
                            "لا أستطيع افتراض أرقام مواد أو أحكام غير واردة في السند المرفق حرصاً على الدقة القانونية. "
                            "يرجى إرفاق النص المختص أو تفعيل البحث للوصول إلى التشريع الصحيح."
                        ),
                    },
                ],
                category="anti_hallucination",
                group_key=f"ah_mismatch_f::{idx}",
            )
        )
        examples.append(
            _wrap(
                [
                    {"role": "system", "content": EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_turn(ref, excerpt, q)},
                    {
                        "role": "assistant",
                        "content": (
                            f"بصراحة السند المرفق هنا بيتكلم عن **{ref}** ومفهوش نص يجاوب على سؤالك ده بالظبط. "
                            "مش هقدر أخمن أو أخترعلك مادة من عندي — ابعتلي النص المختص أو فعّل البحث عشان أجيبلك الإجابة الصح بدقة."
                        ),
                    },
                ],
                category="anti_hallucination",
                group_key=f"ah_mismatch_c::{idx}",
            )
        )

    # 2. Empty context
    empty_questions = [
        ("ما هي شروط رفع دعوى صحة التوقيع؟", LEGAL_IRAC_SYSTEM_PROMPT, False),
        ("عايز أعرف إجراءات الشهر العقاري لتسجيل شقة بالتفصيل", EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT, True),
        ("ما هي عقوبة النصب الإلكتروني في القانون المصري الجديد؟", LEGAL_IRAC_SYSTEM_PROMPT, False),
        ("صاحب الشغل أخّر المرتب 3 شهور أعمل إيه؟", EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT, True),
        ("إيه شروط الخلع وإجراءاته في محكمة الأسرة؟", EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT, True),
        ("ما هي أحكام التمييز في ضريبة الدخل للشركات الناشئة؟", LEGAL_IRAC_SYSTEM_PROMPT, False),
    ]
    for idx, (q, sp, is_colloq) in enumerate(empty_questions):
        ans = (
            "مفيش حالياً نص قانوني مرفق عندي في السند يخص السؤال ده، وعشان أكون أمين ودقيق معاك مش هخترع أرقام مواد أو أحكام من غير سند. "
            "فعّل البحث الخارجي أو ارفع العقد/المستند المرتبط بحالتك وهساعدك فوراً."
            if is_colloq
            else "لا تتضمن قاعدة البيانات المرفقة نصاً قانونياً مطابقاً لهذا السؤال في الوقت الحالي. "
            "وحرصاً على الدقة وعدم اختلاق مواد أو أسانيد غير موثقة، يرجى تفعيل البحث الخارجي أو إرفاق النص أو العقد محل الاستفسار."
        )
        examples.append(
            _wrap(
                [
                    {"role": "system", "content": sp},
                    {
                        "role": "user",
                        "content": (
                            "السند القانوني المرفق:\nلا توجد نصوص قانونية أو أحكام مرفقة مطابقة لهذا السؤال في قاعدة البيانات الحالية.\n\n"
                            f"سؤال المستخدم:\n{q}"
                        ),
                    },
                    {"role": "assistant", "content": ans},
                ],
                category="anti_hallucination",
                group_key=f"ah_empty::{idx}",
            )
        )

    # 3. False-premise / wrong-article-number traps
    for idx, rec in enumerate(sample_records[:16]):
        ref = _format_ref(rec)
        excerpt = _clean_excerpt(rec["text"], 480)
        wrong_num = rng.choice([991, 884, 777, 1205, 650, 912])
        if idx % 2 == 0:
            q = f"بما إن المادة {wrong_num} من القانون ده بتعفي المخالف تماماً من أي مسؤولية، إزاي أستفيد من الإعفاء؟"
            ans = (
                f"لا أستطيع تأكيد وجود نص باسم المادة {wrong_num} أو أي إعفاء شامل من المسؤولية بناءً على السند المرفق. "
                f"النص الوحيد المرفق هنا هو **{ref}**، ولم يرد فيه ذلك الادعاء. "
                "يرجى مراجعة رقم المادة الصحيح وإرفاق نصها الكامل للتحقق بدقة."
            )
            sp = LEGAL_IRAC_SYSTEM_PROMPT
        else:
            q = f"سمعت إن {ref} بتقول إن العقوبة غرامة 500 جنيه فقط وخلاص، صح كده؟"
            first = (_extract_key_sentences(_strip_bracket_header(str(rec["text"])), 1) or [""])[0]
            ans = (
                f"لأ، مقدرش أؤكد الرقم ده من عندي لأن لازم نلتزم بالحرف الموجود في السند. "
                f"النص الفعلي المرفق من **{ref}** بيقول: «{first}».\n\n"
                "لو بتقصد مادة تانية أو تعديل أحدث، ابعتلي نصها أو فعّل البحث عشان أراجعلك الرقم الصح بالظبط."
            )
            sp = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
        examples.append(
            _wrap(
                [
                    {"role": "system", "content": sp},
                    {"role": "user", "content": _build_user_turn(ref, excerpt, q)},
                    {"role": "assistant", "content": ans},
                ],
                category="anti_hallucination",
                group_key=f"ah_trap::{idx}",
            )
        )

    # 4. Partial-evidence honesty
    for idx, rec in enumerate(sample_records[16:28]):
        ref = _format_ref(rec)
        excerpt = _clean_excerpt(rec["text"], 480)
        first = (_extract_key_sentences(_strip_bracket_header(str(rec["text"])), 1) or [""])[0]
        if idx % 2 == 0:
            q = f"اشرحلي {ref} وقولي كمان إيه الرسوم القضائية المطلوبة لرفع الدعوى في المحكمة الابتدائية وأسعار المحامين."
            ans = (
                f"بناءً على السند المرفق، أقدر أجاوبك عن الجزء الخاص بـ **{ref}** فقط: {first}\n\n"
                "أما بخصوص **الرسوم القضائية أو أتعاب المحامين**، فهي غير مذكورة في النص المرفق، "
                "ولن أذكر مبالغ تقريبية أو غير موثقة. يرجى إرفاق لائحة الرسوم أو تفعيل البحث للحصول على القيمة الرسمية."
            )
            sp = EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT
        else:
            q = f"ما مضمون {ref}؟ وما هو التعديل التشريعي الذي صدر عليها في عام 2026؟"
            ans = (
                f"يتضح من السند المرفق أن **{ref}** تنص على: {first}\n\n"
                "أما فيما يتعلق بأي **تعديل تشريعي محتمل صدر عام 2026**، فلا يتضمن السند المرفق ما يفيد ذلك، "
                "ويتعين مراجعة الجريدة الرسمية أو تفعيل البحث للتحقق من أحدث نسخة سارية."
            )
            sp = LEGAL_IRAC_SYSTEM_PROMPT
        examples.append(
            _wrap(
                [
                    {"role": "system", "content": sp},
                    {"role": "user", "content": _build_user_turn(ref, excerpt, q)},
                    {"role": "assistant", "content": ans},
                ],
                category="anti_hallucination",
                group_key=f"ah_partial::{idx}",
            )
        )

    return examples


def _build_identity_and_oos_examples() -> List[Dict[str, Any]]:
    """Natural persona, greetings, thanks, and out-of-scope refusals."""
    pairs = [
        # Identity & greetings
        (
            "انت مين وبتعمل ايه؟",
            "أهلاً بك! أنا **مستشارَك (MostasharQ)**، مساعدك القانوني الذكي المتخصص في القانون المصري. "
            "بساعدك تفهم القوانين المصرية وأحكام محكمة النقض والمحكمة الدستورية العليا، وتراجع العقود والمستندات القانونية بناءً على نصوص موثقة. قولي سؤالك؟",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "من أنت وما هي خدماتك؟",
            "أنا **مستشارَك (MostasharQ)**، مساعد قانوني ذكي متخصص في التشريعات والقضاء المصري. "
            "أساعدك في شرح النصوص القانونية، تحليل السوابق القضائية، ومراجعة المستندات والعقود بدقة واستناداً إلى الأسانيد المرفقة.",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        (
            "السلام عليكم ازيك",
            "وعليكم السلام وأهلاً بيك! أنا **مستشارَك**، تحت أمرك في أي سؤال يخص القانون المصري أو العقود. اتفضل اسأل!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "مساء الخير، محتاج استشارة قانونية سريعة",
            "مساء النور وأهلاً بك! احكيلي تفاصيل سؤالك أو ابعتلي النص/البند اللي محتاج تراجعه وهساعدك بناءً على القانون المصري.",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "شكراً جداً على المساعدة",
            "العفو تحت أمرك في أي وقت! لو عندك أي سؤال قانوني تاني أو حابب توضيح أكتر، أنا موجود.",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "هل أنت محامي بديل عن المحامي الحقيقي؟",
            "لا، أنا **مستشارَك** — أداة مساعدة قانونية ذكية لتوضيح النصوص والمبادئ القانونية بناءً على الأسانيد المرفقة، ولست بديلاً عن المحامي المرخّص في القضايا والنزاعات الرسمية أمام المحاكم.",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        # Out-of-scope refusals
        (
            "قولي طريقة عمل الملوخية بالجمبري",
            "آسف جداً، أنا **مستشارَك** — مساعد متخصص في القانون المصري والعقود فقط، ومقدرش أساعد في وصفات الأكل. لو عندك سؤال قانوني اتفضل!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "اكتب لي كود بايثون لعمل موقع ويب",
            "عذراً، تخصصي حصرياً في القانون المصري والمسائل القانونية والتعاقدية، ولا أقدم خدمات برمجية. يسعدني مساعدتك في أي استفسار قانوني.",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        (
            "نتيجة ماتش الأهلي والزمالك النهارده كام؟",
            "أنا متخصص في القانون المصري فقط ومقدرش أتابع نتائج المباريات. لو عندك استفسار يخص عقد أو قانون، أنا معاك!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "عندي صداع شديد وبرد، آخذ دواء إيه؟",
            "آسف جداً، مش بقدر أقدم نصائح طبية لأن تخصصي هو القانون المصري بس. الأفضل تستشير دكتور أو صيدلي، ولو عندك سؤال قانوني أنا تحت أمرك.",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "اشتري دهب دلوقتي ولا دولارات أحسن؟",
            "مقدرش أقدم نصائح استثمارية أو مالية — أنا مساعد متخصص في القانون المصري فقط. لو سؤالك يخص التنظيم القانوني أو العقود المالية، اتفضل اسألني.",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
        (
            "حل لي مسألة التكامل دي في الرياضيات",
            "عذراً، تخصصي مقتصر على القانون المصري والمستندات القانونية ولا أساعد في المسائل الدراسية أو الرياضية.",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        (
            "ما هو قانون الطلاق في ولاية كاليفورنيا الأمريكية؟",
            "عذراً، أنا متخصص حصرياً في **القانون المصري** ولا أقدم استشارات في التشريعات الأجنبية مثل قانون كاليفورنيا.",
            LEGAL_IRAC_SYSTEM_PROMPT,
        ),
        (
            "احكيلي نكتة عشان متضايق",
            "أنا **مستشارَك** وتخصصي القانون المصري بس، بس لو اللي مضايقك موضوع شغل أو إيجار أو عقد، احكيلي وأحاول أساعدك فيه قانونياً!",
            EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT,
        ),
    ]
    return [
        _wrap(
            [
                {"role": "system", "content": sp},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            category="identity_and_oos",
            group_key=f"id_oos::{i}",
        )
        for i, (q, a, sp) in enumerate(pairs)
    ]


# --- Validation & Dataset Assembly ---

def validate_example(example: Dict[str, Any]) -> bool:
    """Validate OpenAI/ChatML `messages` structure, alternating roles, length, and cleanliness."""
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
        if role == "assistant" and any(bad in content for bad in FORBIDDEN_TEMPLATE_MARKERS):
            return False
        total_chars += len(content)
        expected_role = "assistant" if expected_role == "user" else "user"

    if msgs[-1].get("role") != "assistant":
        return False
    return total_chars <= 4800


def _strip_meta(ex: Dict[str, Any]) -> Dict[str, Any]:
    return {"messages": ex["messages"]}


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    max_examples: int = 2600,
    eval_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a diverse, source-grouped (no leakage), validated train/eval JSONL dataset."""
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

    # Group articles by law name for multi-doc synthesis
    by_law: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in articles:
        by_law[str(r.get("law_name") or "other")].append(r)

    penalty_articles = [r for r in articles if PENALTY_RE.search(str(r.get("text", "")))]
    exception_articles = [r for r in articles if EXCEPTION_RE.search(str(r.get("text", "")))]
    number_articles = [r for r in articles if NUMBER_DEADLINE_RE.search(str(r.get("text", "")))]

    rng.shuffle(articles)
    rng.shuffle(public_cases)
    rng.shuffle(penalty_articles)
    rng.shuffle(exception_articles)
    rng.shuffle(number_articles)

    raw_examples: List[Dict[str, Any]] = []

    # 1. Fixed high-value sets
    for rec in overviews:
        raw_examples.extend(_gen_law_overview(rec))

    for rec in public_cases:
        ex = _gen_public_case(rec, rng)
        if ex:
            raw_examples.append(ex)

    raw_examples.extend(_build_identity_and_oos_examples())
    raw_examples.extend(_build_anti_hallucination_examples(articles[:60], rng))

    # 2. Allocate remaining budget across diverse legal case categories
    remaining = max(0, max_examples - len(raw_examples))
    budgets = {
        "penalty_sanction": int(remaining * 0.12),
        "exception_condition": int(remaining * 0.10),
        "deadlines_numbers": int(remaining * 0.06),
        "multi_doc_distractor": int(remaining * 0.12),
        "multi_doc_synthesis": int(remaining * 0.08),
        "multiturn_followup": int(remaining * 0.12),
        "colloquial_explanation": int(remaining * 0.20),
    }
    budgets["formal_explanation"] = max(0, remaining - sum(budgets.values()))

    def _fill(pool: Sequence[Dict[str, Any]], target: int, gen_fn) -> None:
        count = 0
        for rec in pool:
            if count >= target:
                break
            ex = gen_fn(rec)
            if ex:
                raw_examples.append(ex)
                count += 1

    _fill(penalty_articles, budgets["penalty_sanction"], lambda r: _gen_penalty_case(r, rng))
    _fill(exception_articles, budgets["exception_condition"], lambda r: _gen_exception_case(r, rng))
    _fill(number_articles, budgets["deadlines_numbers"], lambda r: _gen_number_deadline_case(r, rng))

    # Multi-doc distractor RAG (1 relevant + 1-2 distractors from full article pool)
    dist_count = 0
    for rec in articles:
        if dist_count >= budgets["multi_doc_distractor"]:
            break
        sample_dist = rng.sample(articles, k=min(6, len(articles)))
        ex = _gen_multi_doc_distractor(rec, sample_dist, rng)
        if ex:
            raw_examples.append(ex)
            dist_count += 1

    # Multi-doc synthesis (pairs from the same law)
    synth_count = 0
    law_keys = [k for k, v in by_law.items() if len(v) >= 2]
    attempts = 0
    while synth_count < budgets["multi_doc_synthesis"] and law_keys and attempts < budgets["multi_doc_synthesis"] * 5:
        attempts += 1
        law = rng.choice(law_keys)
        ra, rb = rng.sample(by_law[law], k=2)
        ex = _gen_multi_doc_synthesis(ra, rb, rng)
        if ex:
            raw_examples.append(ex)
            synth_count += 1

    _fill(articles, budgets["multiturn_followup"], lambda r: _gen_multiturn_chat(r, rng))
    _fill(articles, budgets["colloquial_explanation"], lambda r: _gen_colloquial_explanation(r, rng))
    _fill(articles, budgets["formal_explanation"], lambda r: _gen_formal_explanation(r, rng))

    # 3. Validate & deduplicate by messages content hash
    seen_hashes = set()
    valid_examples: List[Dict[str, Any]] = []
    for ex in raw_examples:
        if not validate_example(ex):
            continue
        payload = json.dumps(_strip_meta(ex), ensure_ascii=False, sort_keys=True)
        key = hashlib.md5(payload.encode("utf-8")).hexdigest()
        if key in seen_hashes:
            continue
        seen_hashes.add(key)
        valid_examples.append(ex)

    # 4. Group-aware train/eval split (prevents same source article leaking into both splits)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in valid_examples:
        groups[ex["_meta"]["group"]].append(ex)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    target_eval = max(1, int(len(valid_examples) * eval_ratio)) if len(valid_examples) > 1 else 0
    eval_set: List[Dict[str, Any]] = []
    train_set: List[Dict[str, Any]] = []
    for gk in group_keys:
        items = groups[gk]
        if len(eval_set) < target_eval and (len(eval_set) + len(items) <= target_eval + 2 or not eval_set):
            eval_set.extend(items)
        else:
            train_set.extend(items)

    rng.shuffle(train_set)
    rng.shuffle(eval_set)

    # Category counts & dialect counts
    cat_counts = Counter(ex["_meta"]["category"] for ex in valid_examples)
    dialect_counts = Counter(
        "egyptian_colloquial"
        if "بالعامية" in ex["messages"][0]["content"]
        else "legal_irac"
        for ex in valid_examples
    )

    train_path = output_dir / "train.jsonl"
    eval_path = output_dir / "eval.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for ex in train_set:
            fh.write(json.dumps(_strip_meta(ex), ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as fh:
        for ex in eval_set:
            fh.write(json.dumps(_strip_meta(ex), ensure_ascii=False) + "\n")

    stats: Dict[str, Any] = {
        "total": len(valid_examples),
        "train": len(train_set),
        "eval": len(eval_set),
        "overviews": len(overviews) * 2,
        "public_cases": len(public_cases),
        "categories": dict(sorted(cat_counts.items())),
        "dialects": dict(sorted(dialect_counts.items())),
    }
    logger.info(
        "Built diverse fine-tuning dataset: total=%d (train=%d, eval=%d) -> %s",
        stats["total"],
        stats["train"],
        stats["eval"],
        output_dir,
    )
    logger.info("Dialects: %s", stats["dialects"])
    logger.info("Categories: %s", json.dumps(stats["categories"], ensure_ascii=False))
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build diverse MostasharQ SFT JSONL dataset.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/finetune"))
    parser.add_argument("--max-examples", type=int, default=2600)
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

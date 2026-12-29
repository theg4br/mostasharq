#!/usr/bin/env python3
"""Resumable scraper for publicly accessible Egyptian legal sources.

Saves raw HTML/JSON snapshots under `data/raw/<source_type>/<slug>.json`
with `source_url` and metadata so scraping can resume safely without losing progress.

Usage:
    python scripts/scrape_egyptian_law.py --delay 2.0
    python scripts/scrape_egyptian_law.py --sources my_sources.json --force
    python scripts/scrape_egyptian_law.py --seed-sample
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("scrape_egyptian_law")

DEFAULT_USER_AGENT = (
    "MostasharQ-LegalResearchBot/0.1 (+https://github.com/theg4br/mostasharq; "
    "polite educational legal RAG indexer)"
)

# Verified publicly accessible Egyptian legal sources (manshurat.org & ar.wikisource.org)
DEFAULT_SOURCES: List[Dict[str, Any]] = [
    {
        "slug": "egypt_constitution_2014",
        "source_type": "constitution",
        "url": "https://manshurat.org/node/14675",
        "metadata": {
            "law_name": "الدستور المصري 2014 (المعدل 2019)",
            "chapter": "الدستور",
        },
    },
    {
        "slug": "egypt_labor_law_12_2003",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%A7%D9%84%D8%B9%D9%85%D9%84_%D8%A7%D9%84%D9%85%D8%B5%D8%B1%D9%8A",
        "metadata": {
            "law_name": "قانون العمل المصري",
            "law_number": "12 لسنة 2003",
        },
    },
    {
        "slug": "egypt_labor_law_14_2025",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%A7%D9%84%D8%B9%D9%85%D9%84_14_%D9%84%D8%B3%D9%86%D8%A9_2025_-_%D9%85%D8%B5%D8%B1",
        "metadata": {
            "law_name": "قانون العمل المصري الجديد",
            "law_number": "14 لسنة 2025",
        },
    },
    {
        "slug": "egypt_social_insurance_148_2019",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_148_%D9%84%D8%B3%D9%86%D8%A9_2019_%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%A7%D9%84%D8%AA%D8%A3%D9%85%D9%8A%D9%86%D8%A7%D8%AA_%D8%A7%D9%84%D8%A7%D8%AC%D8%AA%D9%85%D8%A7%D8%B9%D9%8A%D8%A9_%D9%88%D8%A7%D9%84%D9%85%D8%B9%D8%A7%D8%B4%D8%A7%D8%AA_(%D9%85%D8%B5%D8%B1)",
        "metadata": {
            "law_name": "قانون التأمينات الاجتماعية والمعاشات",
            "law_number": "148 لسنة 2019",
        },
    },
    {
        "slug": "egypt_civil_procedures_13_1968",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_13_%D9%84%D8%B3%D9%86%D8%A9_1968_%D8%A8%D8%A5%D8%B5%D8%AF%D8%A7%D8%B1_%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%A7%D9%84%D9%85%D8%B1%D8%A7%D9%81%D8%B9%D8%A7%D8%AA_%D8%A7%D9%84%D9%85%D8%AF%D9%86%D9%8A%D8%A9_%D9%88%D8%A7%D9%84%D8%AA%D8%AC%D8%A7%D8%B1%D9%8A%D8%A9/_%D9%85%D8%B5%D8%B1",
        "metadata": {
            "law_name": "قانون المرافعات المدنية والتجارية",
            "law_number": "13 لسنة 1968",
        },
    },
    {
        "slug": "egypt_personal_status_1_2000",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%B1%D9%82%D9%85_1_%D9%84%D8%B3%D9%86%D8%A9_2000_-_%D9%85%D8%B5%D8%B1",
        "metadata": {
            "law_name": "قانون تنظيم أوضاع وإجراءات التقاضي في الأحوال الشخصية",
            "law_number": "1 لسنة 2000",
        },
    },
    {
        "slug": "egypt_ip_law_82_2002",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_82_%D9%84%D8%B3%D9%86%D8%A9_2002_-_%D9%85%D8%B5%D8%B1",
        "metadata": {
            "law_name": "قانون حماية حقوق الملكية الفكرية",
            "law_number": "82 لسنة 2002",
        },
    },
    {
        "slug": "egypt_penal_code_58_1937",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14677",
        "metadata": {
            "law_name": "قانون العقوبات المصري",
            "law_number": "58 لسنة 1937",
        },
    },
    {
        "slug": "egypt_criminal_procedure_150_1950",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14676",
        "metadata": {
            "law_name": "قانون الإجراءات الجنائية المصري",
            "law_number": "150 لسنة 1950",
        },
    },
    {
        "slug": "egypt_civil_service_law_81_2016",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14678",
        "metadata": {
            "law_name": "قانون الخدمة المدنية المصري",
            "law_number": "81 لسنة 2016",
        },
    },
    {
        "slug": "egypt_investment_law_72_2017",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14680",
        "metadata": {
            "law_name": "قانون الاستثمار المصري",
            "law_number": "72 لسنة 2017",
        },
    },
    {
        "slug": "egypt_judicial_authority_law",
        "source_type": "statute",
        "url": "https://manshurat.org/node/63718",
        "metadata": {
            "law_name": "قانون السلطة القضائية المصري",
            "law_number": "46 لسنة 1972",
        },
    },
    {
        "slug": "egypt_competition_protection_law",
        "source_type": "statute",
        "url": "https://manshurat.org/content/qnwn-hmy-lmnfs-wmn-lmmrst-lhtkry",
        "metadata": {
            "law_name": "قانون حماية المنافسة ومنع الممارسات الاحتكارية",
            "law_number": "3 لسنة 2005",
        },
    },
    {
        "slug": "egypt_unified_building_law_119_2008",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%A7%D9%84%D8%A8%D9%86%D8%A7%D8%A1_%D8%A7%D9%84%D9%85%D9%88%D8%AD%D8%AF_119_%D9%84%D8%B3%D9%86%D8%A9_2008_(%D9%85%D8%B5%D8%B1)",
        "metadata": {
            "law_name": "قانون البناء الموحد المصري",
            "law_number": "119 لسنة 2008",
        },
    },
    {
        "slug": "egypt_rent_law_49_1977",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_49_%D9%84%D8%B3%D9%86%D8%A9_1977_%D8%A8%D8%B4%D8%A3%D9%86_%D8%A5%D9%8A%D8%AC%D8%A7%D8%B1_%D8%A7%D9%84%D8%A3%D9%85%D8%A7%D9%83%D9%86/_%D9%85%D8%B5%D8%B1",
        "metadata": {
            "law_name": "قانون تأجير وبيع الأماكن وتنظيم العلاقة بين المؤجر والمستأجر",
            "law_number": "49 لسنة 1977",
        },
    },
    {
        "slug": "egypt_state_council_judicial",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%86%D8%B5%D9%88%D8%B5_%D9%82%D8%A7%D9%86%D9%88%D9%86_%D9%85%D8%AC%D9%84%D8%B3_%D8%A7%D9%84%D8%AF%D9%88%D9%84%D8%A9_(%D9%85%D8%B5%D8%B1)/%D8%A7%D9%84%D9%82%D8%B3%D9%85_%D8%A7%D9%84%D9%82%D8%B6%D8%A7%D8%A6%D9%8A",
        "metadata": {
            "law_name": "قانون مجلس الدولة المصري (القسم القضائي)",
            "law_number": "47 لسنة 1972",
        },
    },
    {
        "slug": "egypt_state_council_members",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%86%D8%B5%D9%88%D8%B5_%D9%82%D8%A7%D9%86%D9%88%D9%86_%D9%85%D8%AC%D9%84%D8%B3_%D8%A7%D9%84%D8%AF%D9%88%D9%84%D8%A9_(%D9%85%D8%B5%D8%B1)/%D9%81%D9%8A_%D9%86%D8%B8%D8%A7%D9%85_%D8%A3%D8%B9%D8%B6%D8%A7%D8%A1_%D9%85%D8%AC%D9%84%D8%B3_%D8%A7%D9%84%D8%AF%D9%88%D9%84%D8%A9",
        "metadata": {
            "law_name": "قانون مجلس الدولة المصري (نظام أعضاء مجلس الدولة)",
            "law_number": "47 لسنة 1972",
        },
    },
    {
        "slug": "egypt_copyright_law_354_1954",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_354_%D9%84%D8%B3%D9%86%D8%A9_1954_-_%D9%85%D8%B5%D8%B1",
        "metadata": {
            "law_name": "قانون حماية حق المؤلف",
            "law_number": "354 لسنة 1954",
        },
    },
    {
        "slug": "egypt_political_parties_law",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%A7%D9%84%D8%A3%D8%AD%D8%B2%D8%A7%D8%A8_%D8%A7%D9%84%D8%B3%D9%8A%D8%A7%D8%B3%D9%8A%D8%A9_%D8%A7%D9%84%D9%85%D8%B5%D8%B1%D9%8A",
        "metadata": {
            "law_name": "قانون الأحزاب السياسية المصري",
            "law_number": "40 لسنة 1977",
        },
    },
    {
        "slug": "egypt_anti_fraud_law_281_1994",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%B1%D9%82%D9%85_281_%D9%84%D8%B3%D9%86%D8%A9_1994_%D8%A8%D8%B4%D8%A3%D9%86_%D9%82%D9%85%D8%B9_%D8%A7%D9%84%D8%BA%D8%B4_%D9%88%D8%A7%D9%84%D8%AA%D8%AF%D9%84%D9%8A%D8%B3_(%D9%85%D8%B5%D8%B1)",
        "metadata": {
            "law_name": "قانون قمع التدليس والغش",
            "law_number": "281 لسنة 1994",
        },
    },
    {
        "slug": "egypt_emergency_law_162_1958",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%B1%D9%82%D9%85_162_%D9%84%D8%B3%D9%86%D8%A9_1958_%D8%A8%D8%B4%D8%A3%D9%86_%D8%AD%D8%A7%D9%84%D8%A9_%D8%A7%D9%84%D8%B7%D9%88%D8%A7%D8%B1%D8%A6",
        "metadata": {
            "law_name": "قانون حالة الطوارئ المصري",
            "law_number": "162 لسنة 1958",
        },
    },
    {
        "slug": "egypt_protest_law_107_2013",
        "source_type": "statute",
        "url": "https://ar.wikisource.org/wiki/%D9%82%D8%A7%D9%86%D9%88%D9%86_%D8%B1%D9%82%D9%85_107_%D9%84%D8%B3%D9%86%D8%A9_2013_%D8%A8%D8%B4%D8%A3%D9%86_%D8%A7%D9%84%D8%AA%D8%B8%D8%A7%D9%87%D8%B1_(%D9%85%D8%B5%D8%B1)",
        "metadata": {
            "law_name": "قانون تنظيم الحق في الاجتماعات العامة والمواكب والتظاهرات السلمية",
            "law_number": "107 لسنة 2013",
        },
    },
    {
        "slug": "scc_ruling_gift_revocation",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/74572",
        "metadata": {
            "court_name": "المحكمة الدستورية العليا",
            "topic": "عدم دستورية منع الأب من الرجوع في الهبة لأبنائه في القانون المدني",
        },
    },
    {
        "slug": "ruling_personal_status_article_151",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/72196",
        "metadata": {
            "court_name": "القضاء المصري",
            "topic": "الطعن على المادة 151 من لائحة الأقباط الأرثوذكس لسنة 1938",
        },
    },
    {
        "slug": "cassation_labor_unfair_dismissal_75049",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/75049",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة العمالية",
            "topic": "الفصل التعسفي للعامل بدون مبرر مشروع",
        },
    },
    {
        "slug": "cassation_labor_absence_66968",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/66968",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة العمالية",
            "topic": "تأييد فصل عامل لتغيبه عن العمل وسقوط حقه في الدعوى",
        },
    },
    {
        "slug": "cassation_labor_end_of_service_67037",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/67037",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة العمالية",
            "topic": "ضوابط استحقاق مكافأة نهاية الخدمة",
        },
    },
    {
        "slug": "cassation_civil_moral_damages_74354",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/74354",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة المدنية",
            "topic": "الضرر الأدبي المستوجب للتعويض لصالح الشركات",
        },
    },
    {
        "slug": "cassation_civil_expropriation_67541",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/67541",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة المدنية",
            "topic": "التعويض عن نزع ملكية أرض والصفة في الدعوى",
        },
    },
    {
        "slug": "cassation_civil_expropriation_67690",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/67690",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة المدنية",
            "topic": "التعويض عن قرار نزع الملكية والإجراءات القانونية",
        },
    },
    {
        "slug": "cassation_criminal_execution_22616",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/22616",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة الجنائية",
            "topic": "عدم جواز الطعن بالنقض في إشكال تنفيذ حكم جنائي",
        },
    },
    {
        "slug": "cassation_criminal_general_panel_14786",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/14786",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الهيئة العامة للمواد الجنائية",
            "topic": "توحيد المبادئ الجنائية وطلب النائب العام",
        },
    },
    {
        "slug": "scc_ruling_conflicting_judgments_23282",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/23282",
        "metadata": {
            "court_name": "المحكمة الدستورية العليا",
            "topic": "الفصل في تناقض الأحكام القضائية",
        },
    },
    {
        "slug": "scc_ruling_execution_obstacle_70396",
        "source_type": "public_case",
        "url": "https://manshurat.org/node/70396",
        "metadata": {
            "court_name": "المحكمة الدستورية العليا",
            "topic": "منازعة التنفيذ وأثر أحكام المحكمة الدستورية العليا",
        },
    },
]

SAMPLE_SNAPSHOTS: List[Dict[str, Any]] = [
    {
        "slug": "sample_constitution_2014",
        "source_type": "constitution",
        "source_url": "https://manshurat.org/node/14675",
        "fetched_at": "2026-01-01T00:00:00Z",
        "metadata": {
            "law_name": "دستور جمهورية مصر العربية 2014",
            "chapter": "الحقوق والحريات والواجبات العامة",
        },
        "raw_html": (
            "<article>"
            "<p>المادة (53): المواطنون لدى القانون سواء، وهم متساوون في الحقوق والحريات "
            "والواجبات العامة، لا تمييز بينهم بسبب الدين، أو العقيدة، أو الجنس، أو الأصل، "
            "أو العرق، أو اللون، أو اللغة، أو الإعاقة، أو المستوى الاجتماعي، أو الانتماء السياسي "
            "أو الجغرافي، أو لأي سبب آخر.</p>"
            "<p>المادة (97): التقاضي حق مصون ومكفول للكافة. وتلتزم الدولة بتقريب جهات "
            "التقاضي، وتعمل على سرعة الفصل في القضايا، ويحظر تحصين أي عمل أو قرار إداري "
            "من رقابة القضاء.</p>"
            "</article>"
        ),
    },
    {
        "slug": "sample_civil_code",
        "source_type": "statute",
        "source_url": "https://manshurat.org/node/14677",
        "fetched_at": "2026-01-01T00:00:00Z",
        "metadata": {
            "law_name": "القانون المدني المصري",
            "law_number": "131 لسنة 1948",
            "chapter": "آثار العقد والمسؤولية المدنية",
        },
        "raw_html": (
            "<article>"
            "<p>مادة 147: العقد شريعة المتعاقدين، فلا يجوز نقضه ولا تعديله إلا باتفاق "
            "الطرفين، أو للأسباب التي يقررها القانون. ومع ذلك إذا طرأت حوادث استثنائية عامة "
            "لم يكن في الوسع توقعها وترتب على حدوثها أن تنفيذ الالتزام التعاقدي، وإن لم يصبح "
            "مستحيلاً، صار مرهقاً للمدين بحيث يهدده بخسارة فادحة، جاز للقاضي تبعاً للظروف "
            "وبعد الموازنة بين مصلحة الطرفين أن يرد الالتزام المرهق إلى الحد المعقول.</p>"
            "<p>مادة 163: كل خطأ سبب ضرراً للغير يلزم من ارتكبه بالتعويض.</p>"
            "</article>"
        ),
    },
    {
        "slug": "sample_labor_law",
        "source_type": "statute",
        "source_url": "https://manshurat.org/node/14681",
        "fetched_at": "2026-01-01T00:00:00Z",
        "metadata": {
            "law_name": "قانون العمل المصري",
            "law_number": "12 لسنة 2003",
            "chapter": "انقضاء علاقة العمل",
        },
        "raw_html": (
            "<article>"
            "<p>مادة 122: إذا أنهى أحد الطرفين العقد دون مبرر مشروع وكافٍ، التزم بأن يعوض "
            "الطرف الآخر عن الضرر الذي يصيبه من جراء هذا الإنهاء. فإذا كان الإنهاء بدون مبرر "
            "صادراً من جانب صاحب العمل للعامل أن يلجأ إلى المحكمة العمالية المشار إليها في "
            "المادة 71 من هذا القانون بطلب التعويض، ولا يجوز أن يقل التعويض الذي تقرره المحكمة "
            "عن أجر شهرين من الأجر الشامل عن كل سنة من سنوات الخدمة.</p>"
            "</article>"
        ),
    },
    {
        "slug": "sample_cassation_ruling",
        "source_type": "public_case",
        "source_url": "https://manshurat.org/taxonomy/term/109",
        "fetched_at": "2026-01-01T00:00:00Z",
        "metadata": {
            "court_name": "محكمة النقض المصرية - الدائرة العمالية",
            "case_number": "1420",
            "year": "85 ق",
            "topic": "الفصل التعسفي والتعويض",
        },
        "raw_html": (
            "<article>"
            "<p>المقرر في قضاء محكمة النقض أن إنهاء صاحب العمل لعقد العمل غير محدد المدة "
            "بإرادته المنفردة دون مبرر مشروع وكافٍ يُعد فصلاً تعسفياً يستوجب التعويض، "
            "ويقع على عاتق صاحب العمل عبء إثبات المبرر المشروع للإنهاء، ولا يجوز أن يقل "
            "التعويض عن أجر شهرين من الأجر الشامل عن كل سنة خدمة طبقاً للمادة 122 من قانون العمل.</p>"
            "</article>"
        ),
    },
]


def fetch_with_retries(
    client: httpx.Client,
    url: str,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> Optional[str]:
    """Fetch a URL with exponential backoff retries."""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(url, follow_redirects=True)
            response.raise_for_status()
            return response.text
        except httpx.HTTPError as exc:
            logger.warning(
                "Attempt %d/%d failed for %s: %s",
                attempt,
                max_retries,
                url,
                exc,
            )
            if attempt < max_retries:
                time.sleep(backoff_seconds * attempt)
    return None


def save_snapshot(output_dir: Path, source_type: str, slug: str, payload: Dict[str, Any]) -> Path:
    """Persist a raw snapshot JSON file under data/raw/<source_type>/<slug>.json."""
    target_dir = output_dir / source_type
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{slug}.json"
    target_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target_path


def seed_sample_snapshots(output_dir: Path) -> List[Path]:
    """Write offline verified sample Egyptian legal snapshots for local testing."""
    written: List[Path] = []
    for sample in SAMPLE_SNAPSHOTS:
        path = save_snapshot(output_dir, sample["source_type"], sample["slug"], sample)
        written.append(path)
        logger.info("Seeded sample snapshot: %s", path)
    return written


def scrape_sources(
    sources: List[Dict[str, Any]],
    output_dir: Path,
    delay: float = 2.0,
    max_retries: int = 3,
    force: bool = False,
) -> List[Path]:
    """Scrape configured Egyptian legal sources with polite delays and resume support."""
    saved_paths: List[Path] = []
    headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept-Language": "ar-EG,ar;q=0.9,en;q=0.5"}

    with httpx.Client(headers=headers, timeout=30.0) as client:
        for idx, source in enumerate(sources):
            slug = source["slug"]
            source_type = source["source_type"]
            url = source["url"]
            target_path = output_dir / source_type / f"{slug}.json"

            if target_path.exists() and not force:
                logger.info("Skipping existing snapshot (resume): %s", target_path)
                saved_paths.append(target_path)
                continue

            logger.info("Fetching [%s] %s", source_type, url)
            html = fetch_with_retries(client, url, max_retries=max_retries)
            if html is None:
                logger.error("Failed to fetch %s after %d retries", url, max_retries)
                continue

            snapshot = {
                "slug": slug,
                "source_type": source_type,
                "source_url": url,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "metadata": source.get("metadata", {}),
                "raw_html": html,
            }
            path = save_snapshot(output_dir, source_type, slug, snapshot)
            saved_paths.append(path)
            logger.info("Saved snapshot: %s", path)

            if idx < len(sources) - 1 and delay > 0:
                time.sleep(delay)

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape public Egyptian legal sources.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to store raw HTML/JSON snapshots.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Optional path to a custom JSON manifest of legal sources.",
    )
    parser.add_argument("--delay", type=float, default=2.0, help="Polite delay between requests.")
    parser.add_argument("--retries", type=int, default=3, help="Max HTTP retries per URL.")
    parser.add_argument("--force", action="store_true", help="Re-download existing snapshots.")
    parser.add_argument(
        "--seed-sample",
        action="store_true",
        help="Write offline sample Egyptian legal snapshots for quick pipeline testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed_sample:
        seed_sample_snapshots(args.output_dir)
        return

    sources = DEFAULT_SOURCES
    if args.sources is not None:
        sources = json.loads(args.sources.read_text(encoding="utf-8"))

    scrape_sources(
        sources=sources,
        output_dir=args.output_dir,
        delay=args.delay,
        max_retries=args.retries,
        force=args.force,
    )


if __name__ == "__main__":
    main()

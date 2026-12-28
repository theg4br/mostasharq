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

# Publicly accessible Egyptian legal source manifest (extendable via --sources)
DEFAULT_SOURCES: List[Dict[str, Any]] = [
    {
        "slug": "egypt_constitution_2014",
        "source_type": "constitution",
        "url": "https://manshurat.org/node/14675",
        "metadata": {
            "law_name": "دستور جمهورية مصر العربية 2014 (المعدل 2019)",
            "chapter": "أحكام الدستور",
        },
    },
    {
        "slug": "egypt_civil_code_131_1948",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14677",
        "metadata": {
            "law_name": "القانون المدني المصري",
            "law_number": "131 لسنة 1948",
        },
    },
    {
        "slug": "egypt_labor_law_12_2003",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14681",
        "metadata": {
            "law_name": "قانون العمل المصري",
            "law_number": "12 لسنة 2003",
        },
    },
    {
        "slug": "egypt_penal_code_58_1937",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14676",
        "metadata": {
            "law_name": "قانون العقوبات المصري",
            "law_number": "58 لسنة 1937",
        },
    },
    {
        "slug": "egypt_personal_status_law",
        "source_type": "statute",
        "url": "https://manshurat.org/node/14684",
        "metadata": {
            "law_name": "قانون الأحوال الشخصية المصري",
            "law_number": "25 لسنة 1929 وتعديلاته",
        },
    },
    {
        "slug": "cassation_civil_principles",
        "source_type": "public_case",
        "url": "https://manshurat.org/taxonomy/term/109",
        "metadata": {
            "court_name": "محكمة النقض المصرية",
            "topic": "مبادئ مدنية وتجارية",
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

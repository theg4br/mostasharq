#!/usr/bin/env python3
"""Clean raw Egyptian legal snapshots, deduplicate via MD5, and apply legal-aware chunking.

Outputs ready-to-ingest JSONL files under `data/processed/`:
  - constitution.jsonl
  - statutes.jsonl
  - public_cases.jsonl

Usage:
    python scripts/clean_and_chunk.py --raw-dir data/raw --output-dir data/processed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Set, Tuple

from bs4 import BeautifulSoup

# Ensure repository root is importable when invoked as a standalone script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.document_parser import (  # noqa: E402
    chunk_text_with_overlap,
    clean_arabic_text,
    normalize_for_dedup,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("clean_and_chunk")

# Matches Arabic article headers like: "المادة (53):", "مادة 147:", "مادة ١٢٢ مكرر -"
ARTICLE_HEADER_RE = re.compile(
    r"(?m)(?:^|\n)\s*((?:ال)?مادة\s*\(?\s*[\d٠-٩]+(?:\s*مكرر(?:\s*[أبجدهوز])?)?\s*\)?\s*[:\-–]?)"
)
ARTICLE_NUM_RE = re.compile(r"[\d]+(?:\s*مكرر(?:\s*[أبجدهوز])?)?")
STRUCTURAL_HEADING_RE = re.compile(
    r"(?m)^\s*((?:الكتاب|الباب|القسم|الفصل)\s+[^\n]{2,90})$"
)

NOISE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "noscript", "iframe", "form")
# Use token boundaries so words like "padding", "reading", or "vector-toc-available" are never falsely stripped
NOISE_CLASS_RE = re.compile(
    r"(?:^|[\s_-])("
    r"ad|ads|advert|banner|sidebar|menu|breadcrumb|share|social|comment|comments|"
    r"mw-editsection|navbox|catlinks|printfooter|mw-jump-link|vector-header"
    r")(?:$|[\s_-])",
    re.I,
)

OUTPUT_FILE_MAP = {
    "constitution": "constitution.jsonl",
    "statute": "statutes.jsonl",
    "public_case": "public_cases.jsonl",
}


def strip_html_noise(raw_html: str) -> str:
    """Remove scripts, navigation, ads, and boilerplate from HTML and return clean Arabic text."""
    soup = BeautifulSoup(raw_html or "", "lxml")

    # Select main content container BEFORE pruning noise classes so outer wrappers are never wiped
    main = (
        soup.find("div", class_="mw-parser-output")
        or soup.find("article")
        or soup.find("main")
        or soup.body
        or soup
    )

    for tag in main.find_all(NOISE_TAGS):
        tag.decompose()

    for tag in main.find_all(attrs={"id": "toc"}):
        tag.decompose()

    for tag in main.find_all(attrs={"class": NOISE_CLASS_RE}):
        tag.decompose()
    for tag in main.find_all(attrs={"id": NOISE_CLASS_RE}):
        tag.decompose()

    text = main.get_text(separator="\n")
    return clean_arabic_text(text)


MIN_ARTICLE_BODY_CHARS = 35
REPEALED_STUB_RE = re.compile(
    r"^(?:ال)?مادة\s*\(?\s*\d+(?:\s*مكرر(?:\s*[أبجدهوز])?)?\s*\)?\s*[:\-–]?\s*"
    r"(?:ملغاة|ملغاه|ألغيت|الغيت|حذفت|محذوفة)\.?$",
    re.I,
)


def _is_low_value_article(text: str) -> bool:
    """Return True for empty stubs or bare 'repealed' placeholders that pollute RAG."""
    stripped = (text or "").strip()
    if len(stripped) < MIN_ARTICLE_BODY_CHARS:
        return True
    if REPEALED_STUB_RE.match(stripped):
        return True
    return False


def _normalize_article_body(text: str) -> str:
    """Normalize article prefix formatting so every record has clean spacing and punctuation."""
    cleaned = clean_arabic_text(text)
    cleaned = re.sub(
        r"^((?:ال)?مادة\s*\(?\s*\d+(?:\s*مكرر(?:\s*[أبجدهوز])?)?\s*\)?)\s*[:\-–]?\s*",
        r"\1: ",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def md5_dedup_hash(text: str) -> str:
    """Compute MD5 hash over aggressively normalized Arabic text (punctuation-insensitive)."""
    normalized = re.sub(r"\W+", " ", normalize_for_dedup(text)).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def split_by_articles(text: str) -> List[Tuple[str, str]]:
    """Split Constitution or Statute text by article (`مادة`) without cutting across articles.

    Returns a list of `(article_number, full_article_text)` tuples.
    """
    cleaned = clean_arabic_text(text)
    if not cleaned:
        return []

    matches = list(ARTICLE_HEADER_RE.finditer(cleaned))
    if not matches:
        return [("", cleaned)]

    articles: List[Tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start(1)
        end = matches[idx + 1].start(1) if idx + 1 < len(matches) else len(cleaned)
        article_body = cleaned[start:end].strip()
        header = match.group(1)
        num_match = ARTICLE_NUM_RE.search(header)
        article_num = num_match.group(0).strip() if num_match else str(idx + 1)
        if article_body:
            articles.append((article_num, article_body))
    return articles


def _build_article_header(metadata: Dict[str, Any], article_number: str) -> str:
    parts: List[str] = []
    if metadata.get("law_name"):
        parts.append(str(metadata["law_name"]))
    if metadata.get("law_number"):
        parts.append(f"قانون رقم {metadata['law_number']}")
    if metadata.get("chapter"):
        parts.append(str(metadata["chapter"]))
    if article_number:
        parts.append(f"مادة {article_number}")
    return f"[{' | '.join(parts)}]\n" if parts else ""


def _build_case_header(metadata: Dict[str, Any]) -> str:
    parts: List[str] = []
    if metadata.get("court_name"):
        parts.append(str(metadata["court_name"]))
    if metadata.get("case_number"):
        parts.append(f"طعن رقم {metadata['case_number']}")
    if metadata.get("year"):
        parts.append(f"لسنة {metadata['year']}")
    if metadata.get("topic"):
        parts.append(str(metadata["topic"]))
    return f"[{' | '.join(parts)}]\n" if parts else ""


def build_law_overview_record(
    source_type: str,
    metadata: Dict[str, Any],
    raw_text: str,
    article_count: int,
    source_url: str,
) -> Dict[str, Any] | None:
    """Dynamically extract a law-level overview chunk (title, article count, and chapters/books)."""
    law_name = str(metadata.get("law_name") or "").strip()
    if not law_name or article_count < 3:
        return None

    law_number = str(metadata.get("law_number") or "").strip()
    headings: List[str] = []
    seen_h: Set[str] = set()
    for match in STRUCTURAL_HEADING_RE.finditer(raw_text):
        h = clean_arabic_text(match.group(1))
        if h and h not in seen_h:
            seen_h.add(h)
            headings.append(h)
        if len(headings) >= 18:
            break

    title_line = f"{law_name} (رقم {law_number})" if law_number else law_name
    lines = [
        f"ملخص وهيكل {title_line}",
        f"إجمالي عدد المواد المستخرجة: {article_count} مادة.",
    ]
    if headings:
        lines.append("الأقسام والكتب والأبواب الرئيسية في القانون:")
        lines.extend(f"- {h}" for h in headings)

    overview_text = "\n".join(lines)
    rec: Dict[str, Any] = {
        "source_type": source_type,
        "law_name": law_name,
        "chapter": "ملخص وهيكل القانون",
        "article_number": "ملخص وهيكل القانون",
        "source_url": source_url,
        "content_hash": md5_dedup_hash(overview_text),
        "text": overview_text,
    }
    if source_type == "statute":
        rec["law_number"] = law_number
    return rec


def process_snapshot(
    snapshot: Dict[str, Any],
    seen_hashes: Set[str],
    max_chunk_chars: int = 750,
    overlap_chars: int = 110,
) -> List[Dict[str, Any]]:
    """Convert a single raw snapshot into deduplicated, legal-aware JSONL records."""
    source_type = str(snapshot.get("source_type", "statute"))
    source_url = str(snapshot.get("source_url", ""))
    metadata = dict(snapshot.get("metadata") or {})

    raw_text = snapshot.get("raw_text")
    if raw_text is None:
        raw_text = strip_html_noise(str(snapshot.get("raw_html", "")))
    else:
        raw_text = clean_arabic_text(str(raw_text))

    if not raw_text:
        return []

    records: List[Dict[str, Any]] = []

    if source_type in ("constitution", "statute"):
        articles = split_by_articles(raw_text)
        overview_rec = build_law_overview_record(
            source_type=source_type,
            metadata=metadata,
            raw_text=raw_text,
            article_count=len(articles),
            source_url=source_url,
        )
        if overview_rec is not None and overview_rec["content_hash"] not in seen_hashes:
            seen_hashes.add(overview_rec["content_hash"])
            records.append(overview_rec)
        for article_number, article_text in articles:
            article_text = _normalize_article_body(article_text)
            if _is_low_value_article(article_text):
                continue
            content_hash = md5_dedup_hash(article_text)
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

            header = _build_article_header(metadata, article_number)
            sub_chunks = (
                [article_text]
                if len(article_text) <= max_chunk_chars
                else chunk_text_with_overlap(
                    article_text,
                    chunk_size=max_chunk_chars,
                    overlap=overlap_chars,
                )
            )
            for part_idx, chunk in enumerate(sub_chunks):
                chunk = chunk.strip()
                if not chunk:
                    continue
                rec: Dict[str, Any] = {
                    "source_type": source_type,
                    "law_name": metadata.get("law_name", ""),
                    "chapter": metadata.get("chapter", ""),
                    "article_number": article_number,
                    "source_url": source_url,
                    "content_hash": f"{content_hash}:{part_idx}" if len(sub_chunks) > 1 else content_hash,
                    "text": f"{header}{chunk}".strip(),
                }
                if source_type == "statute":
                    rec["law_number"] = metadata.get("law_number", "")
                if len(sub_chunks) > 1:
                    rec["chunk_index"] = part_idx
                records.append(rec)
    else:
        # public_case (Court of Cassation rulings / principles)
        content_hash = md5_dedup_hash(raw_text)
        if content_hash in seen_hashes:
            return []
        seen_hashes.add(content_hash)

        header = _build_case_header(metadata)
        sub_chunks = (
            [raw_text]
            if len(raw_text) <= max_chunk_chars
            else chunk_text_with_overlap(
                raw_text,
                chunk_size=max_chunk_chars,
                overlap=overlap_chars,
            )
        )
        for part_idx, chunk in enumerate(sub_chunks):
            rec = {
                "source_type": "public_case",
                "court_name": metadata.get("court_name", "محكمة النقض المصرية"),
                "case_number": metadata.get("case_number", ""),
                "year": metadata.get("year", ""),
                "topic": metadata.get("topic", ""),
                "source_url": source_url,
                "content_hash": f"{content_hash}:{part_idx}" if len(sub_chunks) > 1 else content_hash,
                "text": f"{header}{chunk}".strip(),
            }
            if len(sub_chunks) > 1:
                rec["chunk_index"] = part_idx
            records.append(rec)

    return records


def run_cleaning_pipeline(
    raw_dir: Path,
    output_dir: Path,
    max_chunk_chars: int = 750,
    overlap_chars: int = 110,
) -> Dict[str, int]:
    """Process all raw snapshots under raw_dir into processed JSONL files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: Dict[str, List[Dict[str, Any]]] = {
        "constitution": [],
        "statute": [],
        "public_case": [],
    }
    seen_hashes: Set[str] = set()

    snapshot_files = sorted(raw_dir.rglob("*.json"))
    for snap_path in snapshot_files:
        try:
            snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable snapshot %s: %s", snap_path, exc)
            continue

        records = process_snapshot(
            snapshot,
            seen_hashes=seen_hashes,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        for rec in records:
            st = rec["source_type"]
            grouped.setdefault(st, []).append(rec)

    counts: Dict[str, int] = {}
    for source_type, filename in OUTPUT_FILE_MAP.items():
        records = grouped.get(source_type, [])
        out_path = output_dir / filename
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[filename] = len(records)
        logger.info("Wrote %d records to %s", len(records), out_path)

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and chunk Egyptian legal data.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-chunk-chars", type=int, default=750)
    parser.add_argument("--overlap-chars", type=int, default=110)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_cleaning_pipeline(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        max_chunk_chars=args.max_chunk_chars,
        overlap_chars=args.overlap_chars,
    )


if __name__ == "__main__":
    main()

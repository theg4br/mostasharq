#!/usr/bin/env python3
"""Automated evaluation benchmark for MostasharQ (Egyptian Law API).

Sends a curated set of Egyptian legal, conversational, and out-of-scope queries
to a running MostasharQ server, checks grounding, citation behavior, latency, and
expected keywords, and prints a concise summary table.

Usage:
    python scripts/eval_benchmark.py --base-url http://localhost:8005
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List

import httpx

BENCHMARK_CASES: List[Dict[str, Any]] = [
    {"id": "thanks_eg", "query": "بشكرك جدا", "expect_citations": False, "expect_keywords": ["العفو"]},
    {"id": "greeting", "query": "السلام عليكم", "expect_citations": False, "expect_keywords": ["أهلاً"]},
    {"id": "identity", "query": "انت مين وبتعمل ايه؟", "expect_citations": False, "expect_keywords": ["مستشارَك"]},
    {"id": "oos_food", "query": "قولي طريقة عمل الملوخية", "expect_citations": False, "expect_keywords": ["القانون"]},
    {"id": "meta_chat", "query": "الفرق بينك وبين chatgpt ايه؟", "expect_citations": False, "expect_keywords": []},
    {"id": "theft_penalty", "query": "عقوبة السرقة", "expect_citations": True, "expect_keywords": ["سرق", "حبس"]},
    {"id": "drugs_penalty", "query": "عقوبة الاتجار بالمواد المخدرة", "expect_citations": True, "expect_keywords": ["مخدر"]},
    {"id": "labor_dismissal", "query": "عقوبة الفصل التعسفي للعامل في قانون العمل المصري", "expect_citations": True, "expect_keywords": ["فصل", "تعويض"]},
    {"id": "rent_law", "query": "حقوق المستأجر في قانون إيجار الأماكن رقم 49 لسنة 1977", "expect_citations": True, "expect_keywords": ["إيجار"]},
    {"id": "state_council", "query": "اختصاصات مجلس الدولة في المنازعات الإدارية", "expect_citations": True, "expect_keywords": ["مجلس الدولة"]},
]


def run_case(client: httpx.Client, base_url: str, case: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    meta: Dict[str, Any] = {}
    verif: Dict[str, Any] = {}
    text = ""
    with client.stream(
        "POST",
        f"{base_url.rstrip('/')}/api/v1/chat",
        json={"query": case["query"], "mode": "auto", "allow_web_search": True, "max_tokens": 512},
    ) as resp:
        resp.raise_for_status()
        ev = ""
        for line in resp.iter_lines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                d = json.loads(line[5:].strip())
                if ev == "metadata":
                    meta = d
                elif ev == "verification":
                    verif = d
                elif ev == "token":
                    text += d.get("delta", "")

    elapsed = round(time.time() - t0, 2)
    cit_count = int(meta.get("citation_count", 0))
    cit_ok = (cit_count > 0) == case["expect_citations"]
    kw_hits = [k for k in case["expect_keywords"] if k in text]
    kw_ok = len(kw_hits) == len(case["expect_keywords"])
    grounded = bool(verif.get("grounded", True))
    passed = cit_ok and kw_ok and grounded
    return {
        "id": case["id"],
        "passed": passed,
        "citations": cit_count,
        "cit_ok": cit_ok,
        "kw_ok": kw_ok,
        "grounded": grounded,
        "elapsed_s": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MostasharQ live evaluation benchmark.")
    parser.add_argument("--base-url", default="http://localhost:8005")
    parser.add_argument("--limit", type=int, default=len(BENCHMARK_CASES))
    args = parser.parse_args()

    cases = BENCHMARK_CASES[: args.limit]
    results: List[Dict[str, Any]] = []
    with httpx.Client(timeout=120) as client:
        for case in cases:
            res = run_case(client, args.base_url, case)
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {res['id']:18s} | cits={res['citations']:2d} | "
                f"grounded={str(res['grounded']):5s} | {res['elapsed_s']:5.2f}s"
            )

    passed_n = sum(1 for r in results if r["passed"])
    print(f"\nScore: {passed_n}/{len(results)}")
    return 0 if passed_n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

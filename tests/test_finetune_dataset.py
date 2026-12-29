"""Tests for the MostasharQ diverse SFT fine-tuning dataset generator."""

import json
from pathlib import Path

from scripts.build_finetune_dataset import build_dataset, validate_example
from scripts.clean_and_chunk import run_cleaning_pipeline
from scripts.scrape_egyptian_law import seed_sample_snapshots


def test_build_finetune_dataset_produces_valid_diverse_splits(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    ft_dir = tmp_path / "finetune"

    seed_sample_snapshots(raw_dir)
    run_cleaning_pipeline(raw_dir, processed_dir)
    stats = build_dataset(processed_dir, ft_dir, max_examples=120, eval_ratio=0.2)

    assert stats["total"] >= 20
    assert stats["train"] > 0
    assert stats["eval"] > 0
    assert "categories" in stats and "dialects" in stats
    assert "anti_hallucination" in stats["categories"]
    assert "identity_and_oos" in stats["categories"]

    for split_name in ("train.jsonl", "eval.jsonl"):
        lines = (ft_dir / split_name).read_text(encoding="utf-8").splitlines()
        assert len(lines) > 0
        for line in lines:
            obj = json.loads(line)
            assert "_meta" not in obj
            assert list(obj.keys()) == ["messages"]
            assert validate_example(obj) is True


def test_build_finetune_dataset_includes_multi_doc_and_targeted_cases(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    ft_dir = tmp_path / "finetune"

    records = [
        {
            "source_type": "statute",
            "law_name": "قانون العمل المصري",
            "law_number": "12 لسنة 2003",
            "article_number": str(i),
            "text": (
                f"[قانون العمل المصري | المادة {i}]\n"
                f"يعاقب بغرامة لا تقل عن 5000 جنيه كل من خالف أحكام هذا البند رقم {i} "
                f"خلال مدة 30 يوماً، إلا إذا أثبت وجود عذر قهري ومقبول لدى الجهة المختصة "
                f"قبل انتهاء المهلة المحددة قانوناً ووفق الضوابط المقررة. "
                f"ويلتزم صاحب العمل بتوثيق الإجراءات وإخطار الجهة الإدارية خلال 15 يوماً."
            ),
        }
        for i in range(1, 15)
    ]
    (processed_dir / "statutes.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8",
    )

    stats = build_dataset(processed_dir, ft_dir, max_examples=120, eval_ratio=0.15)
    cats = stats["categories"]

    for expected in (
        "penalty_sanction",
        "exception_condition",
        "deadlines_numbers",
        "multi_doc_distractor",
        "multi_doc_synthesis",
        "multiturn_followup",
        "anti_hallucination",
        "identity_and_oos",
    ):
        assert cats.get(expected, 0) > 0, f"Missing category: {expected}"

    all_text = (ft_dir / "train.jsonl").read_text(encoding="utf-8") + (ft_dir / "eval.jsonl").read_text(encoding="utf-8")
    assert "[سند 2 |" in all_text

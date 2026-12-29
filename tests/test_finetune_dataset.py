"""Tests for the MostasharQ Qwen2.5-3B fine-tuning dataset generator."""

import json
from pathlib import Path

from scripts.build_finetune_dataset import build_dataset, validate_example
from scripts.clean_and_chunk import run_cleaning_pipeline
from scripts.scrape_egyptian_law import seed_sample_snapshots


def test_build_finetune_dataset_produces_valid_chatml_splits(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    ft_dir = tmp_path / "finetune"

    seed_sample_snapshots(raw_dir)
    run_cleaning_pipeline(raw_dir, processed_dir)
    stats = build_dataset(processed_dir, ft_dir, max_examples=50, eval_ratio=0.2)

    assert stats["total"] >= 10
    assert stats["train"] > 0
    assert stats["eval"] > 0

    for split_name in ("train.jsonl", "eval.jsonl"):
        lines = (ft_dir / split_name).read_text(encoding="utf-8").splitlines()
        assert len(lines) > 0
        for line in lines:
            obj = json.loads(line)
            assert validate_example(obj) is True

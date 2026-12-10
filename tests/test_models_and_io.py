"""Tests for Pydantic models and dataset loaders (JSONL, JSON, HuggingFace datasets)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from datasets import Dataset
from pydantic import ValidationError

from ragscore.evaluator import evaluate_dataset
from ragscore.io import load_samples
from ragscore.models import EvalSample

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_eval_sample_validation_strips_and_normalizes_optional_gold() -> None:
    sample = EvalSample(
        question="  What is HTTP 429?  ",
        contexts=["  HTTP 429 indicates rate limiting.  ", "   "],
        answer="  HTTP 429 means Too Many Requests. ",
        gold="   ",
    )
    assert sample.question == "What is HTTP 429?"
    assert sample.contexts == ["HTTP 429 indicates rate limiting."]
    assert sample.gold is None

    with pytest.raises(ValidationError):
        EvalSample(question="   ", contexts=[], answer="Valid answer")

    with pytest.raises(ValidationError):
        EvalSample(question="Valid question?", contexts=[], answer="")


def test_load_samples_jsonl_and_json_formats(tmp_path: Path) -> None:
    row = {
        "id": "s1",
        "question": "What is O(1) space?",
        "contexts": ["O(1) auxiliary space uses constant memory regardless of input size."],
        "answer": "O(1) space uses constant memory regardless of input size.",
    }
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text(json.dumps(row) + "\n\n" + json.dumps(row) + "\n", encoding="utf-8")

    json_wrapped = tmp_path / "wrapped.json"
    json_wrapped.write_text(json.dumps({"samples": [row]}), encoding="utf-8")

    loaded_jsonl = load_samples(jsonl_file)
    loaded_json = load_samples(json_wrapped)
    assert len(loaded_jsonl) == 2
    assert len(loaded_json) == 1
    assert loaded_json[0].gold is None


def test_load_samples_huggingface_dataset_and_disk(tmp_path: Path) -> None:
    records = [
        {
            "question": "Who discovered penicillin?",
            "contexts": ["Alexander Fleming discovered penicillin in 1928."],
            "answer": "Alexander Fleming discovered penicillin in 1928.",
            "gold": "Alexander Fleming.",
        }
    ]
    hf_ds = Dataset.from_list(records)
    in_mem_samples = load_samples(hf_ds)
    assert len(in_mem_samples) == 1
    assert in_mem_samples[0].gold == "Alexander Fleming."

    disk_dir = tmp_path / "hf_arrow"
    hf_ds.save_to_disk(str(disk_dir))
    disk_samples = load_samples(disk_dir)
    assert len(disk_samples) == 1
    assert disk_samples[0].question == "Who discovered penicillin?"


def test_load_samples_malformed_jsonl_reports_line_number(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.jsonl"
    bad_file.write_text(
        '{"question": "Q1?", "contexts": [], "answer": "A1"}\n{not valid json}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=":2:"):
        load_samples(bad_file)


def test_load_samples_non_utf8_raises_value_error(tmp_path: Path) -> None:
    bad_bytes = tmp_path / "latin1.jsonl"
    bad_bytes.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(ValueError, match="UTF-8"):
        load_samples(bad_bytes)


def test_sample_dataset_has_20_valid_public_pairs() -> None:
    sample_path = REPO_ROOT / "data" / "sample.jsonl"
    samples = load_samples(sample_path)
    assert len(samples) == 20

    report = evaluate_dataset(samples, dataset_source="data/sample.jsonl")
    assert report.total_samples == 20
    assert report.abstained_samples >= 1
    assert report.failing_claim_count >= 4
    assert 0.70 <= report.aggregate.overall <= 0.95

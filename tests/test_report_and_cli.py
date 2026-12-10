"""Tests for Markdown/JSON report rendering, CLI commands, and repo hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragscore.cli import main
from ragscore.evaluator import evaluate_dataset
from ragscore.models import EvalSample
from ragscore.report import export_failures_csv, render_markdown_report

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_markdown_report_highlights_failing_claims_and_ascii_clean() -> None:
    samples = [
        EvalSample(
            id="halluc-1",
            question="When did Apollo 11 land on the Moon?",
            contexts=["Apollo 11 landed on the Moon on July 20, 1969."],
            answer=(
                "Apollo 11 landed on the Moon on July 20, 1969. "
                "The crew stayed on the lunar surface for 30 days."
            ),
            gold="Apollo 11 landed on July 20, 1969.",
        )
    ]
    report = evaluate_dataset(samples, dataset_source="unit-test")
    markdown = render_markdown_report(report)

    assert "**[UNSUPPORTED: The crew stayed on the lunar surface for 30 days]**" in markdown
    assert "## Failing Claims" in markdown
    assert "\u2014" not in markdown
    assert "\u2013" not in markdown


def test_export_failures_csv_writes_claim_rows(tmp_path: Path) -> None:
    samples = [
        EvalSample(
            id="csv-1",
            question="When did Apollo 11 land?",
            contexts=["Apollo 11 landed on July 20, 1969."],
            answer="Apollo 11 landed in 1972.",
        )
    ]
    report = evaluate_dataset(samples, dataset_source="csv-test")
    csv_path = export_failures_csv(report, tmp_path / "failures.csv")
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    assert "claim" in lines[0]
    assert "1972" in lines[1]


def test_cli_export_failures_flag(tmp_path: Path) -> None:
    csv_path = tmp_path / "failed.csv"
    exit_code = main(
        [
            "eval",
            str(REPO_ROOT / "data" / "sample.jsonl"),
            "--out",
            str(tmp_path / "report"),
            "--export-failures",
            str(csv_path),
        ]
    )
    assert exit_code == 0
    assert csv_path.is_file()
    assert "claim" in csv_path.read_text(encoding="utf-8")


def test_cli_eval_writes_markdown_and_json_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "out_report"
    dataset_path = REPO_ROOT / "data" / "sample.jsonl"

    exit_code = main(["eval", str(dataset_path), "--out", str(out_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Overall RAGScore:" in captured.out

    md_file = out_dir / "report.md"
    json_file = out_dir / "results.json"
    assert md_file.is_file()
    assert json_file.is_file()

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["total_samples"] == 20
    assert payload["judge_mode"] == "offline"


def test_cli_fail_under_gate_exit_codes(tmp_path: Path) -> None:
    dataset_path = REPO_ROOT / "data" / "sample.jsonl"

    pass_code = main(
        ["eval", str(dataset_path), "--out", str(tmp_path / "pass"), "--fail-under", "0.50"]
    )
    fail_code = main(
        ["eval", str(dataset_path), "--out", str(tmp_path / "fail"), "--fail-under", "0.99"]
    )
    assert pass_code == 0
    assert fail_code == 2


def test_cli_missing_file_and_invalid_threshold_errors(tmp_path: Path) -> None:
    missing_code = main(["eval", str(tmp_path / "does_not_exist.jsonl"), "--out", str(tmp_path)])
    bad_thresh_code = main(
        [
            "eval",
            str(REPO_ROOT / "data" / "sample.jsonl"),
            "--out",
            str(tmp_path),
            "--threshold",
            "1.5",
        ]
    )
    assert missing_code == 1
    assert bad_thresh_code == 2


def test_cli_unwritable_out_path_returns_error_code(tmp_path: Path) -> None:
    blocker_file = tmp_path / "regular_file"
    blocker_file.write_text("not a directory", encoding="utf-8")
    code = main(
        [
            "eval",
            str(REPO_ROOT / "data" / "sample.jsonl"),
            "--out",
            str(blocker_file / "nested"),
        ]
    )
    assert code == 1


def test_multiline_answer_blockquote_and_repeated_claim_highlighting() -> None:
    sample = EvalSample(
        id="multi-1",
        question="When did Apollo 11 land?",
        contexts=["Apollo 11 landed on July 20, 1969."],
        answer=(
            "Apollo 11 landed on July 20, 1969.\n"
            "Mars base Alpha opened in 1972. Mars base Alpha opened in 1972."
        ),
    )
    report = evaluate_dataset([sample], dataset_source="multiline")
    md = render_markdown_report(report)
    assert "> Apollo 11 landed on July 20, 1969." in md
    assert md.count("**[UNSUPPORTED: Mars base Alpha opened in 1972]**") == 2


def test_python_m_module_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    import runpy
    import sys

    argv = sys.argv
    sys.argv = ["ragscore", "--version"]
    try:
        with pytest.raises(SystemExit) as exc:
            runpy.run_module("ragscore", run_name="__main__", alter_sys=True)
        assert exc.value.code == 0
        assert "ragscore" in capsys.readouterr().out
    finally:
        sys.argv = argv


def test_docs_have_no_em_dashes() -> None:
    for doc_name in (
        "README.md",
        "CONTRIBUTING.md",
        "ROADMAP.md",
        "CHANGELOG.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
    ):
        doc_path = REPO_ROOT / doc_name
        if doc_path.exists():
            content = doc_path.read_text(encoding="utf-8")
            assert "\u2014" not in content, f"Found em dash in {doc_name}"
            assert "\u2013" not in content, f"Found en dash in {doc_name}"

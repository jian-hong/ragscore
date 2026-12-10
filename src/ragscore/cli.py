"""Command-line interface for ragscore."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ragscore import __version__
from ragscore.evaluator import evaluate_dataset
from ragscore.io import load_samples
from ragscore.judge import OpenAICompatibleJudge
from ragscore.models import EvalReport
from ragscore.report import export_failures_csv, write_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragscore",
        description=(
            "RAG evaluation kit: faithfulness, context precision/recall, "
            "groundedness, and answer relevancy."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ragscore {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate a JSONL or JSON RAG dataset and generate a report.",
    )
    eval_parser.add_argument(
        "dataset",
        type=Path,
        help="Path to input dataset (.jsonl, .json, or HuggingFace dataset directory).",
    )
    eval_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=Path("report"),
        help="Output directory for report.md and results.json (default: report/).",
    )
    eval_parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
        help="Per-sample score threshold for PASS status (default: 0.70).",
    )
    eval_parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Exit with code 2 if aggregate overall score falls below this bar.",
    )
    eval_parser.add_argument(
        "--llm-judge",
        action="store_true",
        help=(
            "Enable optional OpenAI-compatible LLM judge "
            "(requires RAGSCORE_API_KEY or OPENAI_API_KEY)."
        ),
    )
    eval_parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Model identifier when --llm-judge is enabled (default: gpt-4o-mini).",
    )
    eval_parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="Custom OpenAI-compatible API base URL when --llm-judge is enabled.",
    )
    eval_parser.add_argument(
        "--export-failures",
        type=Path,
        default=None,
        help="Optional path to write unsupported claims as CSV for labeling.",
    )
    return parser


def _print_summary(report: EvalReport, md_path: Path, json_path: Path) -> None:
    agg = report.aggregate
    recall_str = "N/A" if agg.context_recall is None else f"{agg.context_recall:.2f}"
    lines = [
        f"ragscore v{__version__} -- {report.judge_mode} evaluation complete",
        f"Dataset:        {report.dataset_source} ({report.total_samples} samples)",
        "-" * 56,
        f"Faithfulness:       {agg.faithfulness:.2f}",
        f"Groundedness:       {agg.groundedness:.2f}",
        f"Context Precision:  {agg.context_precision:.2f}",
        f"Context Recall:     {recall_str}",
        f"Answer Relevancy:   {agg.answer_relevancy:.2f}",
        "-" * 56,
        f"Overall RAGScore:   {agg.overall:.2f}",
        (
            f"Samples:            {report.passed_samples} passed, "
            f"{report.failed_samples} failed, "
            f"{report.abstained_samples} abstained"
        ),
        f"Failing claims:     {report.failing_claim_count}",
        f"Markdown report:    {md_path}",
        f"JSON results:       {json_path}",
    ]
    print("\n".join(lines))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "eval":
        if not 0.0 <= args.threshold <= 1.0:
            print("Error: --threshold must be between 0.0 and 1.0.", file=sys.stderr)
            return 2

        try:
            judge = (
                OpenAICompatibleJudge(model=args.llm_model, base_url=args.llm_base_url)
                if args.llm_judge
                else None
            )
            samples = load_samples(args.dataset)
            report = evaluate_dataset(
                samples,
                dataset_source=str(args.dataset),
                threshold=args.threshold,
                judge=judge,
            )
            md_path, json_path = write_report(report, args.out)
            if args.export_failures is not None:
                export_failures_csv(report, args.export_failures)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        _print_summary(report, md_path, json_path)

        if args.fail_under is not None and report.aggregate.overall < args.fail_under:
            print(
                f"Gate failed: overall score {report.aggregate.overall:.2f} "
                f"< --fail-under {args.fail_under:.2f}",
                file=sys.stderr,
            )
            return 2
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

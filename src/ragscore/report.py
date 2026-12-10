"""Markdown and JSON report writers with failing-claim span highlighting."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from ragscore.models import EvalReport, SampleResult


def _fmt_score(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def _escape_table_cell(text: str, max_len: int = 56) -> str:
    compact = " ".join(text.split()).replace("|", "\\|")
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


def highlight_failing_claims(answer: str, result: SampleResult) -> str:
    """Annotate unsupported claim spans directly inside the answer text."""
    highlighted = answer
    seen_claims: set[str] = set()
    for verdict in result.failing_claims:
        normalized = verdict.claim.strip().lower()
        if not normalized or normalized in seen_claims:
            continue
        seen_claims.add(normalized)
        pattern = re.compile(re.escape(verdict.claim), re.IGNORECASE)
        if pattern.search(highlighted):
            highlighted = pattern.sub(
                lambda m: f"**[UNSUPPORTED: {m.group(0)}]**",
                highlighted,
            )
    return highlighted


def _sample_status_label(result: SampleResult) -> str:
    if result.passed:
        return "PASS"
    if result.abstained and not result.failing_claims:
        return "ABSTAIN"
    return "FAIL"


def render_markdown_report(report: EvalReport) -> str:
    """Render an EvalReport into a clean laptop-ASCII Markdown document."""
    agg = report.aggregate
    lines: list[str] = [
        "# RAGScore Evaluation Report",
        "",
        f"- **Dataset:** `{report.dataset_source}`",
        f"- **Judge mode:** `{report.judge_mode}`",
        f"- **Pass threshold:** `{report.threshold:.2f}`",
        (
            f"- **Samples:** `{report.total_samples}` total | "
            f"`{report.passed_samples}` passed | "
            f"`{report.failed_samples}` failed | "
            f"`{report.abstained_samples}` abstained | "
            f"`{report.failing_claim_count}` failing claims"
        ),
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Score |",
        "| :--- | ---: |",
        f"| Faithfulness (claim check) | `{agg.faithfulness:.2f}` |",
        f"| Groundedness | `{agg.groundedness:.2f}` |",
        f"| Context Precision | `{agg.context_precision:.2f}` |",
        f"| Context Recall | `{_fmt_score(agg.context_recall)}` |",
        f"| Answer Relevancy | `{agg.answer_relevancy:.2f}` |",
        f"| **Overall RAGScore** | **`{agg.overall:.2f}`** |",
        "",
        "## Failing Claims",
        "",
    ]

    failing_results = [res for res in report.results if res.failing_claims]
    if not failing_results:
        lines.append("No unsupported claims detected across evaluated samples.")
        lines.append("")
    else:
        lines.append(
            f"Detected `{report.failing_claim_count}` unsupported claim(s) across "
            f"`{len(failing_results)}` sample(s):"
        )
        lines.append("")
        for res in failing_results:
            lines.append(f"### [{res.sample_id}] {res.sample.question}")
            lines.append("")
            lines.append("**Answer with failing claims highlighted:**")
            for quote_line in highlight_failing_claims(res.sample.answer, res).splitlines():
                lines.append(f"> {quote_line}" if quote_line.strip() else ">")
            lines.append("")
            lines.append("**Claim diagnostics:**")
            for verdict in res.failing_claims:
                lines.append(
                    f'- `score={verdict.score:.2f}` -> "{verdict.claim}" -- {verdict.reason}'
                )
            lines.append("")

    lines.extend(
        [
            "## Per-Sample Breakdown",
            "",
            (
                "| # | ID | Status | Faithfulness | Groundedness | "
                "Ctx Precision | Ctx Recall | Ans Relevancy | Overall | Question |"
            ),
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for res in report.results:
        sc = res.scores
        status = _sample_status_label(res)
        lines.append(
            f"| {res.index + 1} | `{res.sample_id}` | `{status}` | "
            f"{sc.faithfulness:.2f} | {sc.groundedness:.2f} | "
            f"{sc.context_precision:.2f} | {_fmt_score(sc.context_recall)} | "
            f"{sc.answer_relevancy:.2f} | **{sc.overall:.2f}** | "
            f"{_escape_table_cell(res.sample.question)} |"
        )

    lines.append("")
    return "\n".join(lines)


def export_failures_csv(report: EvalReport, csv_path: str | Path) -> Path:
    """Write one row per unsupported claim for human triage and labeling."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "sample_index",
        "question",
        "answer",
        "claim",
        "reason",
        "claim_score",
        "sample_overall",
        "sample_passed",
    ]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in report.results:
            for verdict in result.failing_claims:
                writer.writerow(
                    {
                        "sample_id": result.sample_id,
                        "sample_index": result.index,
                        "question": result.sample.question,
                        "answer": result.sample.answer,
                        "claim": verdict.claim,
                        "reason": verdict.reason,
                        "claim_score": f"{verdict.score:.4f}",
                        "sample_overall": f"{result.scores.overall:.4f}",
                        "sample_passed": str(result.passed).lower(),
                    }
                )
    return target


def write_report(report: EvalReport, out_dir: str | Path) -> tuple[Path, Path]:
    """Write report.md and results.json into out_dir and return their paths."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    md_path = target_dir / "report.md"
    json_path = target_dir / "results.json"

    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return md_path, json_path

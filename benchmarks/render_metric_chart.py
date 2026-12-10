#!/usr/bin/env python3
"""Render aggregate metric bar chart from offline_eval_sample.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_FILE = REPO_ROOT / "benchmarks" / "results" / "offline_eval_sample.json"
CHART_PATH = REPO_ROOT / "docs" / "images" / "offline_eval_metrics.png"


def main() -> int:
    if not METRICS_FILE.is_file():
        print(f"Missing metrics file: {METRICS_FILE}", file=sys.stderr)
        return 1

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"matplotlib required: {exc}", file=sys.stderr)
        return 1

    payload = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    scores = payload["aggregate_scores"]
    labels = [
        "faithfulness",
        "groundedness",
        "context_precision",
        "context_recall",
        "answer_relevancy",
        "overall",
    ]
    values = [float(scores[key]) for key in labels]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, values, color="#2563eb")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    title = (
        f"Offline eval on {payload['dataset']['sample_count']} samples "
        f"({payload['timing']['wall_seconds']}s wall)"
    )
    ax.set_title(title)
    ax.bar_label(bars, fmt="%.2f", padding=2)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()

    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=144)
    plt.close(fig)
    print(f"Wrote {CHART_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Measure offline CLI eval latency and aggregate scores on the public sample set."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "data" / "sample.jsonl"
OUT_DIR = REPO_ROOT / "benchmarks" / ".bench_out"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def _count_jsonl_rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> int:
    if not DATASET.is_file():
        print(f"Missing dataset: {DATASET}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUT_DIR / "results.json"
    if results_path.exists():
        results_path.unlink()

    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ragscore",
            "eval",
            str(DATASET),
            "--out",
            str(OUT_DIR),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wall_seconds = time.perf_counter() - started

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    agg = payload["aggregate"]
    record = {
        "benchmark": "offline_eval_sample_jsonl",
        "command": (
            f"{sys.executable} -m ragscore eval {DATASET.relative_to(REPO_ROOT)} "
            f"--out benchmarks/.bench_out"
        ),
        "recorded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runner": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor() or platform.machine(),
        },
        "dataset": {
            "path": str(DATASET.relative_to(REPO_ROOT)),
            "sample_count": _count_jsonl_rows(DATASET),
        },
        "timing": {
            "wall_seconds": round(wall_seconds, 4),
            "seconds_per_sample": round(wall_seconds / max(_count_jsonl_rows(DATASET), 1), 4),
        },
        "aggregate_scores": {
            "faithfulness": agg["faithfulness"],
            "groundedness": agg["groundedness"],
            "context_precision": agg["context_precision"],
            "context_recall": agg["context_recall"],
            "answer_relevancy": agg["answer_relevancy"],
            "overall": agg["overall"],
        },
        "cli_stdout_tail": proc.stdout.strip().splitlines()[-3:],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "offline_eval_sample.json"
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Collect pytest test count and coverage for committed benchmark artifacts."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def main() -> int:
    collect = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    collect_line = collect.stdout.strip().splitlines()[-1]
    match = re.search(r"(\d+)\s+test", collect_line)
    test_count = int(match.group(1)) if match else 0

    cov = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--cov=ragscore",
            "--cov-report=term",
            "-q",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    coverage_percent: float | None = None
    for line in cov.stdout.splitlines():
        if line.strip().startswith("TOTAL"):
            parts = line.split()
            if parts and parts[-1].endswith("%"):
                coverage_percent = float(parts[-1].rstrip("%"))
    if coverage_percent is None:
        print("Could not parse coverage from pytest output", file=sys.stderr)
        return 1

    record = {
        "benchmark": "pytest_coverage",
        "command": f"{sys.executable} -m pytest --cov=ragscore --cov-report=term -q",
        "recorded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runner": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "tests_collected": test_count,
        "coverage_percent": round(coverage_percent, 2),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "test_metrics.json"
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

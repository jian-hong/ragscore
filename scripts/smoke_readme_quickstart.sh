#!/usr/bin/env bash
# Matches the README "60-second quickstart" eval step (run from repository root).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if command -v python >/dev/null 2>&1; then
  PY=python
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY=python3
fi
"$PY" -m pip install -e .
"$PY" -m ragscore eval data/sample.jsonl --out report/
test -f report/report.md
test -f report/results.json
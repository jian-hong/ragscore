# ragscore

A RAG evaluation kit: faithfulness, context precision/recall and groundedness, with a one-command report.

![ragscore terminal demo](assets/demo.gif)

[![CI](https://github.com/jian-hong/ragscore/actions/workflows/ci.yml/badge.svg)](https://github.com/jian-hong/ragscore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

## Why

Retrieval-Augmented Generation pipelines fail in different ways: wrong chunks, unsupported answers, or confident hallucinations.
`ragscore` scores those failure modes with claim-level checks and rank-aware retrieval metrics, without requiring a GPU or paid API by default.
You get a Markdown report and JSON artifacts suitable for CI gates and human review in one command.

## 60-second quickstart

Copy-paste from a fresh clone (CI runs the same eval step via `scripts/smoke_readme_quickstart.sh`):

```bash
git clone https://github.com/jian-hong/ragscore.git
cd ragscore
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
ragscore eval data/sample.jsonl --out report/
```

Open `report/report.md` for per-sample scores and highlighted unsupported claims. Optional ship gate:

```bash
ragscore eval data/sample.jsonl --out report/ --fail-under 0.80
```

Export failed claims for labeling:

```bash
ragscore eval data/sample.jsonl --out report/ --export-failures report/failures.csv
```

## Features

- **Five RAG metrics:** faithfulness, groundedness, context precision, context recall, and answer relevancy.
- **Offline by default:** deterministic lexical checks on CPU; no API keys in CI or quickstart.
- **Optional LLM judge:** `--llm-judge` for OpenAI-compatible endpoints when you opt in.
- **Reports and exports:** `report.md`, `results.json`, and `--export-failures` CSV.
- **Python API and loaders:** JSONL, JSON, HuggingFace datasets on disk, and `datasets.Dataset` objects.

## Architecture

```mermaid
flowchart LR
  subgraph inputs
    DS[(JSONL / JSON / HF dataset)]
  end
  subgraph core
    LOAD[load_samples]
    EVAL[evaluate_dataset]
    MET[metrics.py claim + rank checks]
    JUDGE[judge.py optional LLM]
  end
  subgraph outputs
    MD[report.md]
    JSON[results.json]
    CSV[failures.csv optional]
  end
  DS --> LOAD --> EVAL
  EVAL --> MET
  EVAL -.->|when --llm-judge| JUDGE
  EVAL --> MD
  EVAL --> JSON
  EVAL --> CSV
```

## Benchmarks

Measured on the committed public sample set (`data/sample.jsonl`, 20 records). Reproduce:

```bash
pip install -e ".[dev]"
python benchmarks/run_offline_eval_benchmark.py
python benchmarks/run_test_metrics.py
python benchmarks/render_metric_chart.py
```

Raw results: [`benchmarks/results/offline_eval_sample.json`](benchmarks/results/offline_eval_sample.json) and [`benchmarks/results/test_metrics.json`](benchmarks/results/test_metrics.json).

| Metric | Score | Source field |
| :--- | ---: | :--- |
| Offline eval wall time | 0.1538 s | `timing.wall_seconds` in `offline_eval_sample.json` |
| Per-sample eval time | 0.0077 s | `timing.seconds_per_sample` |
| Faithfulness (aggregate) | 0.8333 | `aggregate_scores.faithfulness` |
| Groundedness | 0.7581 | `aggregate_scores.groundedness` |
| Context precision | 0.8750 | `aggregate_scores.context_precision` |
| Context recall | 0.8676 | `aggregate_scores.context_recall` |
| Answer relevancy | 0.8156 | `aggregate_scores.answer_relevancy` |
| Overall RAGScore | 0.8299 | `aggregate_scores.overall` |
| Unit tests collected | 36 | `tests_collected` in `test_metrics.json` |
| Line coverage on `src/ragscore` | 92% | `coverage_percent` in `test_metrics.json` |

Runner note (offline eval): Linux x86_64, Python 3.12.3, recorded `2026-12-10` UTC per the JSON files.

![Offline aggregate metrics](docs/images/offline_eval_metrics.png)

## How ragscore compares

| | **ragscore** | **RAGAS** | **DeepEval** |
| :--- | :--- | :--- | :--- |
| Default offline CI | Yes, no keys | Often needs LLM/embeddings for core metrics | Often needs LLM for core metrics |
| Claim-level faithfulness | Lexical + optional LLM judge | LLM-centric metrics | LLM-centric metrics |
| Context precision (rank-aware) | Built-in AP-style score | Supported in ecosystem | Supported via test cases |
| One-command Markdown report | `ragscore eval` | Framework-specific runners | Pytest-style tests |
| Scope | Focused RAG metric kit | Broader RAG eval framework | General LLM eval framework |

RAGAS and DeepEval are strong when you already run LLM judges at scale; `ragscore` optimizes for fast, key-free regression checks and readable failure reports.

## Roadmap

See [ROADMAP.md](ROADMAP.md) and [open issues](https://github.com/jian-hong/ragscore/issues). Look for [`good first issue`](https://github.com/jian-hong/ragscore/labels/good%20first%20issue) and [`help wanted`](https://github.com/jian-hong/ragscore/labels/help%20wanted) labels.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). New contributors: pick a [`good first issue`](https://github.com/jian-hong/ragscore/labels/good%20first%20issue) or propose a small metric fix with tests.

## Author

Jian Hong (Gerald) Oo

## License

MIT. See [LICENSE](LICENSE).
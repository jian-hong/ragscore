# Benchmarks

All README performance and quality numbers are produced by scripts in this directory.
Re-run on your machine, then commit updated files under `results/` if numbers change.

## Offline eval on `data/sample.jsonl`

```bash
pip install -e .
python benchmarks/run_offline_eval_benchmark.py
python benchmarks/render_metric_chart.py
```

Writes `benchmarks/results/offline_eval_sample.json` and `docs/images/offline_eval_metrics.png`.

## Test count and coverage

```bash
pip install -e ".[dev]"
python benchmarks/run_test_metrics.py
```

Writes `benchmarks/results/test_metrics.json`.
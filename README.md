# ragscore

[![CI](https://github.com/jian-hong/ragscore/actions/workflows/ci.yml/badge.svg)](https://github.com/jian-hong/ragscore/actions/workflows/ci.yml)

A RAG evaluation kit: faithfulness, context precision/recall and groundedness, with a one-command report.

`ragscore` scores Retrieval-Augmented Generation (RAG) outputs offline in milliseconds using claim-level lexical verification, numeric/polarity contradiction checks, and abstain-aware grounding, with an optional OpenAI-compatible LLM judge behind a flag.

## Features

- **Five RAG metrics out of the box:** faithfulness (atomic claim check), groundedness, rank-aware context precision, context recall, and answer relevancy.
- **Abstain and evidence aware:** distinguishes faithful refusals when retrieved context lacks evidence from unsupported hallucinations.
- **Zero-cost offline mode by default:** deterministic token-overlap and NLI heuristics run on CPU with no API keys and no GPU required in CI.
- **Optional LLM judge:** pass `--llm-judge` to score faithfulness and answer relevancy against any OpenAI-compatible chat completions endpoint.
- **One-command report:** generates `report.md` (with failing claims highlighted inline) and machine-readable `results.json`.

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/jian-hong/ragscore.git
cd ragscore
pip install -e .
```

For local development (pytest + ruff):

```bash
pip install -e ".[dev]"
```

## Quickstart

### 1. Run the CLI on the 20-pair public sample dataset

```bash
ragscore eval data/sample.jsonl --out report/
```

Enforce a minimum ship bar in CI (exits with code `2` if aggregate score drops below `0.80`):

```bash
ragscore eval data/sample.jsonl --out report/ --fail-under 0.80
```

Enable the optional OpenAI-compatible LLM judge:

```bash
export RAGSCORE_API_KEY="your-api-key"
ragscore eval data/sample.jsonl --out report/ --llm-judge --llm-model gpt-4o-mini
```

### 2. Python API

```python
from ragscore import evaluate_dataset, load_samples, render_markdown_report

samples = load_samples("data/sample.jsonl")
report = evaluate_dataset(samples, dataset_source="data/sample.jsonl")

print(report.aggregate.model_dump())
print(render_markdown_report(report))
```

`load_samples` accepts `.jsonl` files, `.json` files, Python iterables of dicts, and HuggingFace `datasets.Dataset` objects.

## Demo

![ragscore demo](assets/demo.gif)

### Reproduce locally

1. Run `ragscore eval data/sample.jsonl --out report/` from the repository root.
2. Open `report/report.md` to inspect aggregate metrics, per-sample scores, and the `## Failing Claims` section where hallucinated clauses and polarity contradictions are wrapped in `**[UNSUPPORTED: ...]**` with diagnostic reasons.
3. Inspect `report/results.json` for structured per-claim verdicts and context indices.

### Interactive Notebook

- Run the interactive walkthrough in Google Colab: [Open `notebooks/ragscore_colab_demo.ipynb` in Colab](https://colab.research.google.com/github/jian-hong/ragscore/blob/main/notebooks/ragscore_colab_demo.ipynb)

## Dataset Format

Each JSONL record provides `question`, `contexts` (ordered from top-ranked chunk to lowest-ranked chunk), `answer`, and an optional `gold` reference answer (`id` is also optional):

```json
{
  "id": "qa-01",
  "question": "Who created Python and in what year was version 0.9.0 released?",
  "contexts": [
    "Python was conceived by Guido van Rossum at CWI and version 0.9.0 was released in February 1991."
  ],
  "answer": "Guido van Rossum created Python at CWI, and version 0.9.0 was released in February 1991.",
  "gold": "Guido van Rossum created Python and released version 0.9.0 in February 1991."
}
```

When `gold` is omitted (for example when scoring unlabeled production traffic), `context_recall` is reported as `null` (`N/A` in Markdown) while `faithfulness`, `groundedness`, `context_precision`, and `answer_relevancy` are still computed.

## Metrics Overview

| Metric | Range | What it checks |
| :--- | :--- | :--- |
| `faithfulness` | `0.0 - 1.0` | Fraction of atomic factual claims in `answer` supported by `contexts` (penalizes fabricated numbers and negation flips; rewards clean abstentions). |
| `groundedness` | `0.0 - 1.0` | Continuous evidence density combining content-token grounding in `contexts` with mean claim support. |
| `context_precision` | `0.0 - 1.0` | Rank-weighted Average Precision measuring whether relevant chunks appear ahead of distractors in `contexts`. |
| `context_recall` | `0.0 - 1.0` or `N/A` | Coverage of `gold` claims and key terms across retrieved `contexts` (requires `gold`). |
| `answer_relevancy` | `0.0 - 1.0` | Topical and question-intent alignment between `question` and `answer` (penalizes off-topic text and question parroting). |

## Development

```bash
ruff check src tests
pytest -v --cov=ragscore
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [ROADMAP.md](ROADMAP.md) for planned features.

## License

MIT License. See [LICENSE](LICENSE).

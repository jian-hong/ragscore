# Contributing to ragscore

Thank you for helping improve `ragscore`!

## Development Setup

1. Fork and clone the repository:

```bash
git clone https://github.com/jian-hong/ragscore.git
cd ragscore
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

2. Run the linter and offline test suite:

```bash
ruff check src tests
pytest -v --cov=ragscore
```

3. Verify the CLI end-to-end on the public sample dataset:

```bash
ragscore eval data/sample.jsonl --out report/
```

## Guidelines

- **Keep offline mode free and deterministic:** default evaluation and all CI tests must run without API keys, network access, or paid GPUs. Mock external HTTP transports when testing LLM judge behavior.
- **No secrets or private data:** only commit synthetic or public-domain evaluation examples. Never commit API keys, tokens, or proprietary text.
- **Style and formatting:** target Python 3.11+, keep lines at or under 100 characters (`ruff check src tests`), and use plain ASCII punctuation (`-` and `--`, no em dashes) in documentation and reports.
- **Tests required:** include focused unit tests on hand-crafted cases for any new metric, dataset adapter, or CLI option.

## Picking Up Backlog Work

Check [ROADMAP.md](ROADMAP.md) and GitHub labels:

- [`good first issue`](https://github.com/jian-hong/ragscore/labels/good%20first%20issue) for small starter tasks
- [`help wanted`](https://github.com/jian-hong/ragscore/labels/help%20wanted) for larger features
- `enhancement` for roadmap items

Open a pull request against `main` with a clear summary of changes and test output.

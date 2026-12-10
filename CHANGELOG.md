# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - 2025-12-10

### Added

- Offline RAG metrics: faithfulness, groundedness, context precision/recall, answer relevancy.
- `ragscore eval` CLI with Markdown and JSON reports and optional `--fail-under` gate.
- Optional OpenAI-compatible LLM judge behind `--llm-judge` (skipped in CI).
- `--export-failures` CSV export for unsupported claims.
- Public 20-sample JSONL dataset, Colab notebook, and benchmark scripts under `benchmarks/`.

[0.1.0]: https://github.com/jian-hong/ragscore/releases/tag/v0.1.0
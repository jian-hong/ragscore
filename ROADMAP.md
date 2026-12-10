# ragscore Roadmap

Planned post-MVP enhancements for `ragscore`, organized by theme.

Pick items labeled [`good first issue`](https://github.com/jian-hong/ragscore/labels/good%20first%20issue)
or [`help wanted`](https://github.com/jian-hong/ragscore/labels/help%20wanted) on GitHub when you want a starter task.
Open a draft issue if an item below is not filed yet.

## Benchmarks and Adapters

1. **HotpotQA and public RAG benchmark adapter** - built-in loaders and schema mappers for HotpotQA and standard open RAG evaluation splits.
2. **Integration with LangChain / LlamaIndex adapters** - one-call trace converters turning LangChain and LlamaIndex retrieval runs into `EvalSample` lists.
3. **Synthetic hard-negative context generator** - create lexical near-miss distractor chunks from existing corpora to stress-test retriever precision and model abstention.

## Metrics and Statistical Rigor

4. **Embedding-based context precision** - optional dense similarity backend (`sentence-transformers`) alongside lexical Average Precision.
5. **Multi-hop faithfulness** - explicit chain-of-evidence claim verification across multiple dependent retrieved chunks.
6. **Chunking ablations helper** - sweep chunk sizes and overlaps against `context_precision` and `context_recall` in one command.
7. **Bootstrap confidence intervals** - report 95% confidence intervals on aggregate metrics so pipeline diffs separate signal from sample noise.

## LLM Judge and Cost Controls

8. **LLM-as-judge with rubric templates** - customizable domain rubrics (strict factual, medical/legal citation, concise support) for `--llm-judge`.
9. **Cost estimate for LLM judge runs** - dry-run token and USD estimator (`--dry-run-cost`) before sending batches to an LLM endpoint.

## Reporting, Visualization, and Workflow

10. **HTML report with filters** - interactive standalone HTML output filtering samples by pass/fail/abstain status and metric thresholds.
11. **Hallucination span highlighter** - character-offset span alignment mapping unsupported tokens directly back to answer substrings.
12. **Compare two RAG pipelines side-by-side** - `ragscore compare run_a.jsonl run_b.jsonl` diffing aggregate deltas and per-question regressions.
13. **Export Wrong-case CSV for labeling** - dump failed samples and unsupported claims to CSV for rapid human triage and annotation.
14. **GitHub Action for eval on PR** - reusable composite GitHub Action posting metric summaries and failing claims on pull requests.
15. **Docs: how to set a ship / no-ship bar** - practical guide for calibrating `faithfulness`, `context_precision`, and `--fail-under` gates in production CI.

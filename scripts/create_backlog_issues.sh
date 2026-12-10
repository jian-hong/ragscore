#!/usr/bin/env bash
# Idempotently create the 15 ragscore backlog GitHub Issues labeled "enhancement".
# Requires an authenticated `gh` CLI with `issues:write` permission on jian-hong/ragscore.

set -euo pipefail

REPO="${RAGSCORE_GH_REPO:-jian-hong/ragscore}"

existing_titles="$(gh issue list --repo "$REPO" --state all --limit 200 --json title --jq '.[].title')"

create_backlog_issue() {
  local title="$1"
  local body="$2"
  if printf '%s\n' "$existing_titles" | grep -Fxq "$title"; then
    echo "Skipping existing issue: $title"
    return 0
  fi
  echo "Creating issue: $title"
  gh issue create --repo "$REPO" --title "$title" --label "enhancement" --body "$body"
}

create_backlog_issue \
  "HotpotQA and a public RAG benchmark adapter" \
  "Add built-in dataset adapters converting HotpotQA and a public RAG benchmark split into \`EvalSample\` JSONL/in-memory records so users can benchmark pipelines with one flag."

create_backlog_issue \
  "LLM-as-judge with rubric templates" \
  "Support pluggable YAML/JSON rubric templates for \`--llm-judge\` (for example strict factual grounding, citation completeness, and domain-specific grading scales)."

create_backlog_issue \
  "Chunking ablations helper" \
  "Add a helper CLI/API command to evaluate multiple chunk size and overlap configurations side-by-side against \`context_precision\` and \`context_recall\`."

create_backlog_issue \
  "Embedding-based context precision" \
  "Add an optional \`sentence-transformers\` dense-embedding backend for \`context_precision\` to catch semantic paraphrases when lexical overlap is sparse."

create_backlog_issue \
  "Multi-hop faithfulness" \
  "Extend claim verification to explicitly trace multi-hop entity bridges across two or more retrieved passages and report the supporting context chain."

create_backlog_issue \
  "HTML report with filters" \
  "Generate a standalone zero-dependency \`report.html\` alongside \`report.md\` supporting interactive filtering by PASS/FAIL/ABSTAIN status and metric thresholds."

create_backlog_issue \
  "Compare two RAG pipelines side-by-side" \
  "Implement \`ragscore compare baseline.jsonl candidate.jsonl --out diff_report/\` to surface aggregate score deltas, newly introduced hallucinations, and fixed regressions."

create_backlog_issue \
  "Cost estimate for LLM judge runs" \
  "Add a \`--estimate-cost\` / dry-run option that counts prompt/completion token budgets and prints estimated API cost before invoking \`--llm-judge\`."

create_backlog_issue \
  "Hallucination span highlighter" \
  "Record exact character start/end offsets for unsupported claims and ungrounded numeric/entity tokens in \`ClaimVerdict\` for fine-grained UI and report highlighting."

create_backlog_issue \
  "Integration with LangChain / LlamaIndex adapters" \
  "Provide lightweight converters importing retrieval + generation outputs from LangChain \`Document\` runs and LlamaIndex \`Response\` objects directly into \`EvalSample\`."

create_backlog_issue \
  "Synthetic hard-negative context generator" \
  "Build an offline utility that perturbs entities, dates, or polarity in gold passages to synthesize hard-negative distractor contexts for retrieval and abstention testing."

create_backlog_issue \
  "Bootstrap confidence intervals" \
  "Compute non-parametric bootstrap 95% confidence intervals on \`AggregateScores\` so small evaluation sets report statistical uncertainty."

create_backlog_issue \
  "Docs: how to set a ship / no-ship bar" \
  "Write an engineering guide on calibrating \`--threshold\` and \`--fail-under\` bars across faithfulness, groundedness, and context precision for CI release gates."

create_backlog_issue \
  "GitHub Action for eval on PR" \
  "Publish a reusable GitHub Action workflow/composite action that runs \`ragscore eval\` on pull requests and posts a Markdown summary comment with failing claims."

create_backlog_issue \
  "Export Wrong-case CSV for labeling" \
  "Add \`--export-failures failures.csv\` to export failed samples, retrieved contexts, and unsupported claims into a flat CSV ready for human review and relabeling."

"""ragscore: Lightweight RAG evaluation kit with offline lexical and optional LLM metrics."""

from __future__ import annotations

__version__ = "0.1.0"

from ragscore.evaluator import evaluate_dataset, evaluate_sample
from ragscore.io import load_samples
from ragscore.judge import JudgeBackend, OpenAICompatibleJudge
from ragscore.metrics import (
    check_claim_against_contexts,
    score_answer_relevancy,
    score_context_precision,
    score_context_recall,
    score_faithfulness,
    score_groundedness,
)
from ragscore.models import (
    AggregateScores,
    ClaimVerdict,
    EvalReport,
    EvalSample,
    SampleResult,
    SampleScores,
)
from ragscore.report import highlight_failing_claims, render_markdown_report, write_report

__all__ = [
    "__version__",
    "AggregateScores",
    "ClaimVerdict",
    "EvalReport",
    "EvalSample",
    "JudgeBackend",
    "OpenAICompatibleJudge",
    "SampleResult",
    "SampleScores",
    "check_claim_against_contexts",
    "evaluate_dataset",
    "evaluate_sample",
    "highlight_failing_claims",
    "load_samples",
    "render_markdown_report",
    "score_answer_relevancy",
    "score_context_precision",
    "score_context_recall",
    "score_faithfulness",
    "score_groundedness",
    "write_report",
]

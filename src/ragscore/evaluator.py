"""Sample and dataset evaluation orchestrators."""

from __future__ import annotations

from collections.abc import Sequence

from ragscore.judge import JudgeBackend
from ragscore.metrics import (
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
from ragscore.text import is_abstention, split_claims


def evaluate_sample(
    sample: EvalSample,
    *,
    index: int = 0,
    threshold: float = 0.70,
    judge: JudgeBackend | None = None,
) -> SampleResult:
    """Evaluate a single RAG sample in offline lexical mode or with an optional LLM judge."""
    abstained = is_abstention(sample.answer)

    if judge is not None:
        raw_claims = [c for c in split_claims(sample.answer) if not is_abstention(c)]
        if not raw_claims and abstained:
            verdicts: list[ClaimVerdict] = []
            faithfulness = 1.0
        elif not raw_claims:
            verdicts = []
            faithfulness = 0.0
        else:
            verdicts = judge.judge_claims(sample.question, sample.contexts, raw_claims)
            supported = sum(1 for v in verdicts if v.supported)
            faithfulness = round(supported / len(verdicts), 4)

        answer_relevancy = (
            0.0 if abstained else judge.judge_answer_relevancy(sample.question, sample.answer)
        )
    else:
        faithfulness, verdicts = score_faithfulness(sample.answer, sample.contexts)
        answer_relevancy = score_answer_relevancy(
            sample.question,
            sample.answer,
            sample.contexts,
        )

    groundedness = score_groundedness(sample.answer, sample.contexts, verdicts=verdicts)
    context_precision = score_context_precision(
        sample.question,
        sample.contexts,
        gold=sample.gold,
        answer=sample.answer,
    )
    context_recall = score_context_recall(sample.contexts, sample.gold)

    active_metrics: list[float] = [
        faithfulness,
        groundedness,
        context_precision,
        answer_relevancy,
    ]
    if context_recall is not None:
        active_metrics.append(context_recall)
    overall = round(sum(active_metrics) / len(active_metrics), 4)

    scores = SampleScores(
        faithfulness=faithfulness,
        groundedness=groundedness,
        context_precision=context_precision,
        context_recall=context_recall,
        answer_relevancy=answer_relevancy,
        overall=overall,
    )

    has_failing_claims = any(not verdict.supported for verdict in verdicts)
    passed = (
        not has_failing_claims and scores.faithfulness >= threshold and scores.overall >= threshold
    )

    return SampleResult(
        index=index,
        sample=sample,
        abstained=abstained,
        scores=scores,
        claims=verdicts,
        passed=passed,
    )


def evaluate_dataset(
    samples: Sequence[EvalSample],
    *,
    dataset_source: str = "in-memory",
    threshold: float = 0.70,
    judge: JudgeBackend | None = None,
) -> EvalReport:
    """Evaluate a collection of RAG samples and compute aggregate metrics."""
    if not samples:
        raise ValueError("Cannot evaluate an empty sample list.")

    results = [
        evaluate_sample(sample, index=idx, threshold=threshold, judge=judge)
        for idx, sample in enumerate(samples)
    ]

    count = len(results)
    mean_faithfulness = round(sum(r.scores.faithfulness for r in results) / count, 4)
    mean_groundedness = round(sum(r.scores.groundedness for r in results) / count, 4)
    mean_precision = round(sum(r.scores.context_precision for r in results) / count, 4)
    mean_relevancy = round(sum(r.scores.answer_relevancy for r in results) / count, 4)
    mean_overall = round(sum(r.scores.overall for r in results) / count, 4)

    recalls = [r.scores.context_recall for r in results if r.scores.context_recall is not None]
    mean_recall = round(sum(recalls) / len(recalls), 4) if recalls else None

    passed_samples = sum(1 for r in results if r.passed)
    abstained_samples = sum(1 for r in results if r.abstained)
    failing_claim_count = sum(len(r.failing_claims) for r in results)

    aggregate = AggregateScores(
        faithfulness=mean_faithfulness,
        groundedness=mean_groundedness,
        context_precision=mean_precision,
        context_recall=mean_recall,
        answer_relevancy=mean_relevancy,
        overall=mean_overall,
    )

    return EvalReport(
        dataset_source=dataset_source,
        judge_mode="llm" if judge is not None else "offline",
        threshold=threshold,
        total_samples=count,
        passed_samples=passed_samples,
        failed_samples=count - passed_samples,
        abstained_samples=abstained_samples,
        failing_claim_count=failing_claim_count,
        aggregate=aggregate,
        results=results,
    )

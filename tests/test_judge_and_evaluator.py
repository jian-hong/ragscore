"""Tests for optional LLM judge backend and dataset evaluator orchestration."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ragscore.evaluator import evaluate_dataset, evaluate_sample
from ragscore.judge import OpenAICompatibleJudge
from ragscore.models import EvalSample


def test_llm_judge_requires_api_key_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAGSCORE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="RAGSCORE_API_KEY"):
        OpenAICompatibleJudge()


def test_llm_judge_with_mock_transport_end_to_end() -> None:
    calls: list[dict[str, Any]] = []

    def fake_transport(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> dict[str, Any]:
        calls.append({"url": url, "payload": payload, "headers": headers, "timeout": timeout})
        system_msg = payload["messages"][0]["content"]
        if "faithfulness" in system_msg:
            content = (
                "```json\n"
                + json.dumps(
                    {
                        "verdicts": [
                            {
                                "supported": True,
                                "score": 0.96,
                                "best_context_index": 0,
                                "reason": "Directly stated in context[0].",
                            },
                            {
                                "supported": False,
                                "score": 0.05,
                                "best_context_index": None,
                                "reason": "Fabricated release location.",
                            },
                        ]
                    }
                )
                + "\n```"
            )
        else:
            content = json.dumps({"score": 0.88})

        return {"choices": [{"message": {"content": content}}]}

    judge = OpenAICompatibleJudge(
        api_key="test-placeholder-token",
        model="mock-judge-v1",
        base_url="https://mock.local/v1/",
        transport=fake_transport,
    )

    sample = EvalSample(
        id="llm-01",
        question="Who discovered penicillin and when?",
        contexts=["Alexander Fleming discovered penicillin in September 1928 in London."],
        answer=(
            "Alexander Fleming discovered penicillin in September 1928, "
            "and commercial production opened in Sydney in 1929."
        ),
        gold="Alexander Fleming discovered penicillin in 1928.",
    )

    report = evaluate_dataset([sample], dataset_source="mock", judge=judge)
    assert report.judge_mode == "llm"
    assert len(calls) == 2
    assert calls[0]["url"] == "https://mock.local/v1/chat/completions"
    assert report.results[0].scores.faithfulness == 0.5
    assert report.results[0].scores.answer_relevancy == 0.88
    assert len(report.results[0].failing_claims) == 1
    assert "Fabricated" in report.results[0].failing_claims[0].reason


def test_evaluate_sample_without_gold_computes_remaining_metrics() -> None:
    sample = EvalSample(
        question="What hash size does SHA-1 produce in Git?",
        contexts=["Standard Git computes a 160-bit SHA-1 hash over objects."],
        answer="Git computes a 160-bit SHA-1 hash over objects.",
        gold=None,
    )
    result = evaluate_sample(sample)
    assert result.scores.context_recall is None
    assert result.scores.faithfulness == 1.0
    assert result.scores.overall > 0.80
    assert result.passed is True


def test_llm_judge_coerces_non_list_verdicts_and_bad_scores() -> None:
    def malformed_transport(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> dict[str, Any]:
        content = json.dumps({"verdicts": {"unexpected": "dict"}, "score": "not-a-float"})
        return {"choices": [{"message": {"content": content}}]}

    judge = OpenAICompatibleJudge(
        api_key="test-placeholder-token",
        transport=malformed_transport,
    )
    verdicts = judge.judge_claims("Q?", ["Some context."], ["Unverified claim"])
    assert len(verdicts) == 1
    assert verdicts[0].supported is False
    assert verdicts[0].score == 0.0
    assert judge.judge_answer_relevancy("Q?", "Answer") == 0.0

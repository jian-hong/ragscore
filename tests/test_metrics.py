"""Unit tests for ragscore offline lexical and heuristic NLI metrics."""

from __future__ import annotations

import pytest

from ragscore.metrics import (
    check_claim_against_contexts,
    score_answer_relevancy,
    score_context_precision,
    score_context_recall,
    score_faithfulness,
    score_groundedness,
)


def test_faithfulness_fully_supported_multi_claim() -> None:
    contexts = [
        "Python was conceived by Guido van Rossum at CWI in the Netherlands. "
        "Version 0.9.0 was first released in February 1991."
    ]
    answer = (
        "Guido van Rossum conceived Python at CWI. "
        "Version 0.9.0 was released in February 1991."
    )
    score, verdicts = score_faithfulness(answer, contexts)
    assert score == 1.0
    assert len(verdicts) == 2
    assert all(v.supported for v in verdicts)


def test_faithfulness_partial_hallucination_compound_clause() -> None:
    contexts = [
        "Mary Shelley published the first edition of Frankenstein anonymously in London in 1818."
    ]
    answer = (
        "Mary Shelley published Frankenstein anonymously in London in 1818, "
        "and she won the Nobel Prize in Literature in 1824."
    )
    score, verdicts = score_faithfulness(answer, contexts)
    assert score == 0.5
    assert len(verdicts) == 2
    assert verdicts[0].supported is True
    assert verdicts[1].supported is False
    assert "1824" in verdicts[1].reason


def test_faithfulness_numeric_mismatch_flagged() -> None:
    contexts = ["The Treaty of Rome was signed on March 25, 1957 by six countries."]
    verdict = check_claim_against_contexts(
        "The Treaty of Rome was signed on March 25, 1963 by six countries",
        contexts,
    )
    assert verdict.supported is False
    assert "1963" in verdict.reason
    assert verdict.score < 0.4


def test_faithfulness_negation_flip_contradiction() -> None:
    contexts = [
        "SQLite is an embedded database engine that does not require a separate server process."
    ]
    score, verdicts = score_faithfulness(
        "SQLite requires a separate server process.",
        contexts,
    )
    assert score == 0.0
    assert len(verdicts) == 1
    assert verdicts[0].supported is False
    assert "polarity" in verdicts[0].reason.lower()


def test_faithfulness_subordinate_negation_not_false_positive() -> None:
    contexts = [
        "Python 0.9.0 was released by Guido van Rossum in 1991, not in 1985."
    ]
    score, verdicts = score_faithfulness(
        "Python 0.9.0 was released by Guido van Rossum in 1991.",
        contexts,
    )
    assert score == 1.0
    assert verdicts[0].supported is True


def test_faithfulness_multi_context_synthesis() -> None:
    contexts = [
        "Tim Berners-Lee worked as a software engineer at CERN near Geneva.",
        "The initial World Wide Web information management proposal was written in March 1989.",
    ]
    score, verdicts = score_faithfulness(
        "Tim Berners-Lee wrote the initial World Wide Web proposal at CERN in March 1989.",
        contexts,
    )
    assert score == 1.0
    assert verdicts[0].supported is True


def test_faithfulness_abstention_scores_faithful() -> None:
    contexts = ["Mars has a thin carbon dioxide atmosphere."]
    score, verdicts = score_faithfulness(
        "The provided context does not contain enough information to answer this question.",
        contexts,
    )
    assert score == 1.0
    assert verdicts == []


def test_faithfulness_empty_contexts() -> None:
    score, verdicts = score_faithfulness(
        "Mercury orbits closest to the Sun.",
        [],
    )
    assert score == 0.0
    assert len(verdicts) == 1
    assert verdicts[0].supported is False


def test_groundedness_distinguishes_full_partial_and_ungrounded() -> None:
    contexts = [
        "Adenine pairs with thymine via 2 hydrogen bonds in double-stranded DNA."
    ]
    full = score_groundedness(
        "Adenine pairs with thymine via 2 hydrogen bonds in double-stranded DNA.",
        contexts,
    )
    partial = score_groundedness(
        "Adenine pairs with thymine via 2 hydrogen bonds, and uracil forms 5 covalent bridges.",
        contexts,
    )
    ungrounded = score_groundedness(
        "Quarks interact via gluons inside protons and neutrons.",
        contexts,
    )
    assert full > 0.85
    assert full > partial > ungrounded
    assert ungrounded == 0.0


def test_context_precision_rank_sensitivity() -> None:
    question = "What default TCP port does HTTPS use?"
    gold = "HTTPS uses TCP port 443 over TLS by default."
    relevant = "HTTPS secures HTTP over TLS and uses TCP port 443 by default."
    distractor_a = "SMTP mail submission commonly uses TCP port 587."
    distractor_b = "DNS queries typically use UDP port 53."

    top_ranked = score_context_precision(question, [relevant, distractor_a], gold=gold)
    second_ranked = score_context_precision(question, [distractor_a, relevant], gold=gold)
    third_ranked = score_context_precision(
        question, [distractor_a, distractor_b, relevant], gold=gold
    )
    none_relevant = score_context_precision(question, [distractor_a, distractor_b], gold=gold)

    assert top_ranked == 1.0
    assert second_ranked == 0.5
    assert third_ranked == pytest.approx(1 / 3, abs=1e-3)
    assert none_relevant == 0.0


def test_context_precision_ignores_question_word_distractor() -> None:
    question = "Who created Python and when was it released?"
    gold = "Guido van Rossum created Python and released it in 1991."
    snake_distractor = "A python is a non-venomous constrictor snake native to Asia and Africa."
    true_chunk = "Guido van Rossum created the Python language and released it in 1991."

    precision = score_context_precision(
        question,
        [snake_distractor, true_chunk],
        gold=gold,
    )
    assert precision == 0.5


def test_context_recall_full_partial_zero_and_optional_gold() -> None:
    gold = (
        "Neil Armstrong walked on the Moon in 1969, "
        "and Michael Collins piloted the Command Module Columbia."
    )
    full_ctx = [
        "Neil Armstrong walked on the Moon during Apollo 11 in 1969.",
        "Michael Collins piloted the Command Module Columbia in lunar orbit.",
    ]
    half_ctx = ["Neil Armstrong walked on the Moon during Apollo 11 in 1969."]
    unrelated_ctx = ["Jupiter is the largest planet in the Solar System."]

    assert score_context_recall(full_ctx, None) is None
    assert score_context_recall([], gold) == 0.0
    full_score = score_context_recall(full_ctx, gold)
    half_score = score_context_recall(half_ctx, gold)
    zero_score = score_context_recall(unrelated_ctx, gold)

    assert full_score is not None and full_score >= 0.90
    assert half_score is not None and 0.35 <= half_score <= 0.65
    assert zero_score == 0.0


def test_answer_relevancy_direct_vs_off_topic_vs_parrot() -> None:
    question = "When was the Treaty of Rome signed?"
    direct = score_answer_relevancy(
        question,
        "The Treaty of Rome was signed on March 25, 1957.",
    )
    missing_date = score_answer_relevancy(
        question,
        "The Treaty of Rome was signed in Italy by European nations.",
    )
    parrot = score_answer_relevancy(
        question,
        "The Treaty of Rome was signed.",
    )
    off_topic = score_answer_relevancy(
        question,
        "Chlorophyll absorbs red and blue wavelengths during photosynthesis.",
    )

    assert direct >= 0.85
    assert direct > missing_date > parrot > off_topic
    assert off_topic == 0.0


def test_answer_relevancy_context_bridged_short_entity() -> None:
    question = "What is the capital city of Japan?"
    contexts = ["Tokyo is the capital city and most populous metropolitan area of Japan."]

    relevant_short = score_answer_relevancy(question, "Tokyo.", contexts=contexts)
    wrong_short = score_answer_relevancy(question, "Potassium.", contexts=contexts)

    assert relevant_short >= 0.70
    assert wrong_short == 0.0


def test_comma_grouped_numbers_percentages_and_initials_handling() -> None:
    contexts = [
        "1. J. R. R. Tolkien published The Hobbit with 1,000 copies sold and 50% reserved."
    ]
    score, verdicts = score_faithfulness(
        "1. J. R. R. Tolkien published The Hobbit with 1000 copies sold and 50% reserved.",
        contexts,
    )
    assert score == 1.0
    assert len(verdicts) == 1
    assert verdicts[0].supported is True


def test_unrelated_second_sentence_negation_and_empty_claim_tokens() -> None:
    contexts = ["Paris is the capital of France. Paris is not the capital of Italy."]
    verdict = check_claim_against_contexts("Paris is the capital of France", contexts)
    assert verdict.supported is True

    no_content = check_claim_against_contexts("No.", contexts)
    assert no_content.supported is False
    assert score_context_recall(contexts, "No.") is None

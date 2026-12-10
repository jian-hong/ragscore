"""Offline lexical and heuristic NLI metrics for RAG evaluation."""

from __future__ import annotations

import re

from ragscore.models import ClaimVerdict
from ragscore.text import (
    content_tokens,
    extract_numbers,
    has_negation_flip,
    is_abstention,
    split_claims,
    split_sentences,
    token_bigrams,
)

_TEMPORAL_QUESTION_RE = re.compile(
    r"\b(?:when|what\s+year|what\s+date|which\s+year|which\s+century)\b",
    re.I,
)
_QUANTITY_QUESTION_RE = re.compile(
    r"\b(?:how\s+many|how\s+much|what\s+percentage|how\s+long|how\s+far|how\s+old)\b",
    re.I,
)
_NUMBER_WORD_RE = re.compile(
    r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"dozen|hundred|thousand|million|billion|first|second|third|century)\b",
    re.I,
)


def _best_evidence_sentence(claim_toks: set[str], context: str) -> tuple[str, float]:
    sentences = split_sentences(context)
    if not sentences:
        return context.strip(), 0.0
    best_sent = sentences[0]
    best_cov = -1.0
    for sent in sentences:
        sent_toks = set(content_tokens(sent))
        cov = len(claim_toks & sent_toks) / len(claim_toks) if claim_toks else 0.0
        if cov > best_cov:
            best_cov = cov
            best_sent = sent
    return best_sent, max(0.0, best_cov)


def check_claim_against_contexts(
    claim: str,
    contexts: list[str],
    *,
    support_threshold: float = 0.55,
) -> ClaimVerdict:
    """Verify a single factual claim against retrieved contexts using lexical + NLI heuristics."""
    if not contexts:
        return ClaimVerdict(
            claim=claim,
            supported=False,
            score=0.0,
            best_context_index=None,
            evidence_span=None,
            reason="No retrieved contexts provided.",
        )

    claim_tok_list = content_tokens(claim)
    claim_toks = set(claim_tok_list)
    if not claim_toks:
        return ClaimVerdict(
            claim=claim,
            supported=False,
            score=0.0,
            best_context_index=None,
            evidence_span=None,
            reason="No verifiable factual tokens in claim.",
        )

    claim_bigrams = token_bigrams(claim_tok_list)
    claim_nums = extract_numbers(claim)

    best_idx = 0
    best_raw_overlap = 0.0
    best_span = ""
    best_flip = False

    all_ctx_toks: set[str] = set()
    all_ctx_bigrams: set[tuple[str, str]] = set()
    all_ctx_nums: set[str] = set()

    for idx, ctx in enumerate(contexts):
        ctx_tok_list = content_tokens(ctx)
        ctx_toks = set(ctx_tok_list)
        ctx_bigrams = token_bigrams(ctx_tok_list)
        ctx_nums = extract_numbers(ctx)

        all_ctx_toks |= ctx_toks
        all_ctx_bigrams |= ctx_bigrams
        all_ctx_nums |= ctx_nums

        tok_cov = len(claim_toks & ctx_toks) / len(claim_toks)
        bigram_cov = (
            len(claim_bigrams & ctx_bigrams) / len(claim_bigrams) if claim_bigrams else tok_cov
        )
        combined = min(1.0, 0.85 * tok_cov + 0.15 * bigram_cov)

        ev_sent, _ = _best_evidence_sentence(claim_toks, ctx)
        flip = has_negation_flip(claim, ev_sent)

        if combined > best_raw_overlap or (combined == best_raw_overlap and not flip and best_flip):
            best_raw_overlap = combined
            best_idx = idx
            best_span = ev_sent
            best_flip = flip

    # Allow multi-chunk synthesis when facts span multiple retrieved passages
    union_tok_cov = len(claim_toks & all_ctx_toks) / len(claim_toks)
    union_bigram_cov = (
        len(claim_bigrams & all_ctx_bigrams) / len(claim_bigrams)
        if claim_bigrams
        else union_tok_cov
    )
    union_overlap = min(1.0, 0.85 * union_tok_cov + 0.15 * union_bigram_cov)
    raw_score = max(best_raw_overlap, union_overlap)

    missing_nums = sorted(claim_nums - all_ctx_nums)
    if best_flip:
        penalized = round(raw_score * 0.25, 4)
        return ClaimVerdict(
            claim=claim,
            supported=False,
            score=penalized,
            best_context_index=best_idx,
            evidence_span=best_span or None,
            reason=f"Contradicts context[{best_idx}] polarity (negation mismatch).",
        )

    if missing_nums:
        penalized = round(raw_score * 0.35, 4)
        missing_display = ", ".join(missing_nums)
        return ClaimVerdict(
            claim=claim,
            supported=False,
            score=penalized,
            best_context_index=best_idx if raw_score > 0 else None,
            evidence_span=best_span if raw_score > 0 else None,
            reason=(
                f"Unsupported numeric detail ({missing_display}) not found in context "
                f"(lexical overlap={raw_score:.2f})."
            ),
        )

    final_score = round(raw_score, 4)
    supported = final_score >= support_threshold
    synthesized = union_overlap > best_raw_overlap and best_raw_overlap < support_threshold
    if supported and synthesized:
        return ClaimVerdict(
            claim=claim,
            supported=True,
            score=final_score,
            best_context_index=None,
            evidence_span=None,
            reason=f"Supported across multiple contexts (combined overlap={final_score:.2f}).",
        )
    if supported:
        reason = f"Supported by context[{best_idx}] (overlap={final_score:.2f})."
    else:
        reason = (
            f"Insufficient lexical support in retrieved contexts (max overlap={final_score:.2f})."
        )

    return ClaimVerdict(
        claim=claim,
        supported=supported,
        score=final_score,
        best_context_index=best_idx if final_score > 0 else None,
        evidence_span=best_span if final_score > 0 else None,
        reason=reason,
    )


def score_faithfulness(
    answer: str,
    contexts: list[str],
    *,
    support_threshold: float = 0.55,
) -> tuple[float, list[ClaimVerdict]]:
    """Compute claim-level faithfulness score and detailed per-claim verdicts."""
    raw_claims = split_claims(answer)
    factual_claims = [c for c in raw_claims if not is_abstention(c)]

    if not factual_claims:
        # Pure abstention makes zero unsupported factual claims
        if is_abstention(answer):
            return 1.0, []
        return 0.0, []

    verdicts = [
        check_claim_against_contexts(claim, contexts, support_threshold=support_threshold)
        for claim in factual_claims
    ]
    supported_count = sum(1 for verdict in verdicts if verdict.supported)
    return round(supported_count / len(verdicts), 4), verdicts


def score_groundedness(
    answer: str,
    contexts: list[str],
    verdicts: list[ClaimVerdict] | None = None,
) -> float:
    """Measure continuous evidence anchoring of answer tokens and claims in contexts."""
    if is_abstention(answer):
        factual_claims = [c for c in split_claims(answer) if not is_abstention(c)]
        if not factual_claims:
            return 1.0

    if not contexts:
        return 0.0

    ans_tokens = content_tokens(answer)
    if not ans_tokens:
        return 0.0

    ctx_vocab: set[str] = set()
    ctx_nums: set[str] = set()
    for ctx in contexts:
        ctx_vocab |= set(content_tokens(ctx))
        ctx_nums |= extract_numbers(ctx)

    matched_tokens = sum(1 for tok in ans_tokens if tok in ctx_vocab)
    token_density = matched_tokens / len(ans_tokens)

    ans_nums = extract_numbers(answer)
    if ans_nums and (ans_nums - ctx_nums):
        ungrounded_frac = len(ans_nums - ctx_nums) / len(ans_nums)
        token_density *= max(0.25, 1.0 - 0.65 * ungrounded_frac)

    if verdicts is None:
        _, verdicts = score_faithfulness(answer, contexts)

    if not verdicts:
        return round(min(1.0, max(0.0, token_density)), 4)

    mean_claim_score = sum(v.score for v in verdicts) / len(verdicts)
    blended = 0.5 * token_density + 0.5 * mean_claim_score
    return round(min(1.0, max(0.0, blended)), 4)


def score_context_precision(
    question: str,
    contexts: list[str],
    gold: str | None = None,
    answer: str | None = None,
    *,
    relevance_threshold: float = 0.35,
) -> float:
    """Compute rank-aware Average Precision over retrieved context passages."""
    if not contexts:
        return 0.0

    q_toks = set(content_tokens(question, drop_question_words=True))
    reference_text = (
        gold
        if (gold and gold.strip())
        else (answer if (answer and not is_abstention(answer)) else question)
    )
    ref_toks = set(content_tokens(reference_text, drop_question_words=True))
    if not ref_toks:
        ref_toks = q_toks
    if not ref_toks:
        return 0.0

    novel_ref_toks = ref_toks - q_toks
    ref_claims = split_claims(reference_text)

    relevance_flags: list[bool] = []
    for ctx in contexts:
        ctx_toks = set(content_tokens(ctx))
        full_cov = len(ref_toks & ctx_toks) / len(ref_toks)
        if novel_ref_toks:
            novel_cov = len(novel_ref_toks & ctx_toks) / len(novel_ref_toks)
            chunk_score = 0.75 * novel_cov + 0.25 * full_cov
        else:
            chunk_score = full_cov

        # Also credit chunks that strongly support at least one atomic reference claim
        claim_bar = max(0.5, relevance_threshold)
        claim_hit = False
        for rc in ref_claims:
            rc_toks = set(content_tokens(rc, drop_question_words=True))
            rc_novel = rc_toks - q_toks
            target = rc_novel if rc_novel else rc_toks
            if target and (len(target & ctx_toks) / len(target)) >= claim_bar:
                claim_hit = True
                break

        relevance_flags.append(chunk_score >= relevance_threshold or claim_hit)

    total_relevant = sum(1 for flag in relevance_flags if flag)
    if total_relevant == 0:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, is_rel in enumerate(relevance_flags, start=1):
        if is_rel:
            hits += 1
            precision_sum += hits / rank

    return round(precision_sum / total_relevant, 4)


def score_context_recall(
    contexts: list[str],
    gold: str | None,
) -> float | None:
    """Measure how completely retrieved contexts cover ground-truth facts in gold."""
    if gold is None or not gold.strip():
        return None
    if not contexts:
        return 0.0

    gold_toks = set(content_tokens(gold))
    if not gold_toks:
        return None

    ctx_vocab: set[str] = set()
    ctx_nums: set[str] = set()
    for ctx in contexts:
        ctx_vocab |= set(content_tokens(ctx))
        ctx_nums |= extract_numbers(ctx)

    token_recall = len(gold_toks & ctx_vocab) / len(gold_toks)

    gold_claims = split_claims(gold)
    if not gold_claims:
        return round(token_recall, 4)

    claim_scores: list[float] = []
    for gc in gold_claims:
        gc_toks = set(content_tokens(gc))
        if not gc_toks:
            continue
        cov = len(gc_toks & ctx_vocab) / len(gc_toks)
        gc_nums = extract_numbers(gc)
        if gc_nums and (gc_nums - ctx_nums):
            cov *= 0.35
        claim_scores.append(cov)

    if not claim_scores:
        return round(token_recall, 4)

    mean_claim_cov = sum(claim_scores) / len(claim_scores)
    recall = 0.6 * mean_claim_cov + 0.4 * token_recall
    return round(min(1.0, max(0.0, recall)), 4)


def score_answer_relevancy(
    question: str,
    answer: str,
    contexts: list[str] | None = None,
) -> float:
    """Measure lexical and question-intent alignment between question and answer."""
    cleaned_answer = answer.strip()
    if not cleaned_answer or is_abstention(cleaned_answer):
        return 0.0

    q_toks = set(content_tokens(question, drop_question_words=True))
    ans_tok_list = content_tokens(cleaned_answer, drop_question_words=True)
    ans_toks = set(ans_tok_list)

    if not ans_toks:
        return 0.0
    if not q_toks:
        return 0.5

    direct_overlap = len(q_toks & ans_toks) / len(q_toks)

    # Context-bridged topicality for short entity answers (e.g. "Tokyo." for "Capital of Japan?")
    bridged_overlap = 0.0
    if direct_overlap < 0.5 and contexts and len(ans_toks) <= 5:
        for ctx in contexts:
            for sent in split_sentences(ctx):
                sent_toks = set(content_tokens(sent, drop_question_words=True))
                if ans_toks <= sent_toks:
                    co_occ = len(q_toks & sent_toks) / len(q_toks)
                    bridged_overlap = max(bridged_overlap, 0.85 * co_occ)

    topic_score = max(direct_overlap, bridged_overlap)
    if topic_score == 0.0:
        return 0.0

    # Check question-intent responsiveness
    novel_info = ans_toks - q_toks
    if not novel_info:
        # Purely parroting the question words without adding an answer
        return round(0.2 * topic_score, 4)

    if _TEMPORAL_QUESTION_RE.search(question):
        intent_score = 1.0 if _NUMBER_WORD_RE.search(cleaned_answer) else 0.35
    elif _QUANTITY_QUESTION_RE.search(question):
        intent_score = 1.0 if _NUMBER_WORD_RE.search(cleaned_answer) else 0.35
    else:
        intent_score = 1.0

    # Mild penalty if the answer dilutes relevant content with excessive unrelated text
    focus_ratio = len(q_toks & ans_toks) / max(1, len(ans_toks))
    focus_bonus = min(1.0, 0.75 + 0.5 * focus_ratio) if bridged_overlap == 0 else 0.9

    raw = (0.65 * topic_score + 0.35 * intent_score) * focus_bonus
    return round(min(1.0, max(0.0, raw)), 4)

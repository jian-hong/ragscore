"""Lightweight lexical tokenization, claim splitting, abstention, and polarity helpers."""

from __future__ import annotations

import re

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "across",
        "after",
        "again",
        "against",
        "all",
        "along",
        "also",
        "am",
        "among",
        "an",
        "and",
        "any",
        "are",
        "around",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "beyond",
        "both",
        "but",
        "by",
        "can",
        "could",
        "despite",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "inside",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "outside",
        "over",
        "own",
        "per",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "throughout",
        "to",
        "too",
        "toward",
        "towards",
        "under",
        "unlike",
        "until",
        "up",
        "upon",
        "very",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

QUESTION_FRAMING_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "many",
        "much",
        "explain",
        "describe",
        "name",
        "tell",
        "give",
        "list",
        "define",
        "state",
    }
)

NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "neither",
        "without",
        "cannot",
        "cant",
        "couldnt",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "wont",
        "wouldnt",
        "shouldnt",
        "mustnt",
        "hasnt",
        "havent",
        "hadnt",
        "lack",
        "lacks",
        "lacking",
    }
)

_DONT_STRIP_S: frozenset[str] = frozenset(
    {
        "mars",
        "venus",
        "uranus",
        "paris",
        "texas",
        "laos",
        "wales",
        "athens",
        "physics",
        "optics",
        "ethics",
        "mathematics",
        "economics",
        "genetics",
        "linguistics",
        "news",
        "series",
        "species",
        "gas",
        "bus",
        "plus",
        "atlas",
        "virus",
        "campus",
        "status",
        "focus",
        "corpus",
        "consensus",
        "charles",
        "james",
        "thomas",
        "guido",
    }
)

_ABSTAIN_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:not\s+enough|insufficient|no\s+relevant)\s+(?:information|context|evidence|data)\b",
        r"\b(?:cannot|can't|unable\s+to)\s+(?:answer|determine|verify|confirm)\b",
        r"\b(?:context|passage|document)s?\s+(?:do|does)\s+not\s+(?:contain|mention|provide|specify|state|include)\b",
        r"\bnot\s+(?:mentioned|provided|specified|stated|found)\s+in\s+the\s+(?:provided\s+)?(?:context|passage|document)s?\b",
        r"\bi\s+(?:do\s+not|don't)\s+(?:know|have\s+enough\s+information)\b",
        r"\babstain(?:ing)?\b",
    )
)

_ABBREV_RE = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|approx|ca|U\.S|U\.K)\.",
    re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_LIST_MARKER_RE = re.compile(r"(?:^|(?<=\n))(\s*\d+)\.(?=\s)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_COMPOUND_CLAUSE_RE = re.compile(r"\s*;\s*|\s*,\s+(?:and|but|while|whereas)\s+", re.IGNORECASE)
_RAW_TOKEN_RE = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?%?|[A-Za-z0-9]+(?:[.'/-][A-Za-z0-9]+)*%?")
_NUMBER_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:%|(?=\b))")
_CLAUSE_BOUNDARY_RE = re.compile(r"[,;:.!?()]")


def is_abstention(text: str) -> bool:
    """Return True when text explicitly abstains due to missing context evidence."""
    cleaned = text.strip()
    if not cleaned:
        return False
    return any(pattern.search(cleaned) for pattern in _ABSTAIN_PATTERNS)


def normalize_token(token: str) -> str:
    """Normalize casing, punctuation, and light English inflections for overlap matching."""
    cleaned = token.lower().strip(".'/-")
    if not cleaned:
        return ""
    if any(ch.isdigit() for ch in cleaned):
        return cleaned.replace(",", "")

    alpha = cleaned.replace("'", "")
    if alpha in STOPWORDS or alpha in NEGATION_TOKENS or alpha in _DONT_STRIP_S:
        return alpha
    if len(alpha) <= 3 or not alpha.isalpha():
        return alpha

    if alpha.endswith("ies") and len(alpha) > 4:
        alpha = alpha[:-3] + "y"
    elif alpha.endswith("ing") and len(alpha) >= 6:
        stem = alpha[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        alpha = stem
    elif alpha.endswith("ed") and len(alpha) >= 5:
        stem = alpha[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        alpha = stem
    elif (
        alpha.endswith("es")
        and len(alpha) >= 5
        and (alpha[-3] in "sxz" or alpha.endswith(("ches", "shes")))
    ):
        alpha = alpha[:-2]
    elif (
        alpha.endswith("s")
        and len(alpha) >= 4
        and alpha not in _DONT_STRIP_S
        and not alpha.endswith(("ss", "us", "is", "as", "os"))
    ):
        alpha = alpha[:-1]

    if alpha.endswith("e") and len(alpha) >= 5 and alpha not in _DONT_STRIP_S:
        alpha = alpha[:-1]

    return alpha


def content_tokens(text: str, *, drop_question_words: bool = False) -> list[str]:
    """Extract normalized content-bearing tokens, excluding stopwords and negation markers."""
    result: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text):
        raw_clean = raw.lower().replace("'", "")
        if raw_clean in STOPWORDS or raw_clean in NEGATION_TOKENS:
            continue
        if drop_question_words and raw_clean in QUESTION_FRAMING_WORDS:
            continue
        norm = normalize_token(raw)
        if not norm or norm in STOPWORDS or norm in NEGATION_TOKENS:
            continue
        if drop_question_words and norm in QUESTION_FRAMING_WORDS:
            continue
        result.append(norm)
    return result


def token_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Build adjacent normalized token bigrams."""
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def extract_numbers(text: str) -> set[str]:
    """Extract normalized standalone numeric literals (years, counts, decimals, percentages)."""
    return {match.group(0).replace(",", "") for match in _NUMBER_RE.finditer(text)}


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while preserving common abbreviations and decimals."""
    cleaned = text.strip()
    if not cleaned:
        return []
    protected = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "<DOT>", cleaned)
    protected = _INITIAL_RE.sub(r"\1<DOT>", protected)
    protected = _LIST_MARKER_RE.sub(r"\1<LISTDOT>", protected)
    parts = _SENTENCE_SPLIT_RE.split(protected)
    sentences: list[str] = []
    for part in parts:
        restored = part.replace("<DOT>", ".").strip()
        restored = re.sub(r"^\s*\d+<LISTDOT>\s*", "", restored)
        restored = restored.replace("<LISTDOT>", ".").strip()
        restored = re.sub(r"^[-*•]\s+", "", restored).strip()
        if restored:
            sentences.append(restored)
    return sentences


def split_claims(text: str) -> list[str]:
    """Decompose an answer or reference into atomic factual claims."""
    claims: list[str] = []
    for sentence in split_sentences(text):
        subclauses = _COMPOUND_CLAUSE_RE.split(sentence)
        if len(subclauses) > 1 and all(len(content_tokens(c)) >= 3 for c in subclauses):
            for clause in subclauses:
                cleaned = clause.strip().rstrip(".!?")
                if cleaned:
                    claims.append(cleaned)
        else:
            cleaned = sentence.strip().rstrip(".!?")
            if cleaned:
                claims.append(cleaned)
    return claims


def negated_scope_tokens(text: str, window: int = 3) -> set[str]:
    """Return normalized content tokens falling immediately under a negation marker."""
    negated: set[str] = set()
    for clause in _CLAUSE_BOUNDARY_RE.split(text):
        raw_words = _RAW_TOKEN_RE.findall(clause)
        for idx, raw in enumerate(raw_words):
            lower_clean = raw.lower().replace("'", "")
            if lower_clean in NEGATION_TOKENS:
                collected = 0
                for follow in raw_words[idx + 1 :]:
                    follow_clean = follow.lower().replace("'", "")
                    if follow_clean in STOPWORDS or follow_clean in NEGATION_TOKENS:
                        continue
                    norm = normalize_token(follow)
                    if norm:
                        negated.add(norm)
                        collected += 1
                        if collected >= window:
                            break
    return negated


def has_negation_flip(claim: str, evidence: str) -> bool:
    """Detect whether a claim and a matching evidence span assert opposite polarity."""
    claim_toks = set(content_tokens(claim))
    ev_toks = set(content_tokens(evidence))
    if not claim_toks or not ev_toks:
        return False

    shared = claim_toks & ev_toks
    if len(shared) / len(claim_toks) < 0.5:
        return False

    claim_neg = negated_scope_tokens(claim)
    ev_neg = negated_scope_tokens(evidence)

    # Evidence negates a predicate that the claim asserts positively
    if (ev_neg - claim_neg) & claim_toks:
        return True
    # Claim negates a predicate that the evidence asserts positively
    if (claim_neg - ev_neg) & ev_toks:
        return True
    return False

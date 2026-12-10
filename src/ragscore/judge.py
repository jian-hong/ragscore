"""Optional LLM-as-judge backend using an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol

from ragscore.models import ClaimVerdict

TransportFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class JudgeBackend(Protocol):
    """Protocol implemented by optional LLM judge backends."""

    def judge_claims(
        self,
        question: str,
        contexts: list[str],
        claims: list[str],
    ) -> list[ClaimVerdict]: ...

    def judge_answer_relevancy(
        self,
        question: str,
        answer: str,
    ) -> float: ...


def _default_transport(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"LLM judge HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM judge connection failed: {exc.reason}") from exc


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _extract_json_object(content: str) -> dict[str, Any]:
    stripped = content.strip()
    fenced = _JSON_BLOCK_RE.search(stripped)
    if fenced:
        stripped = fenced.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        stripped = stripped[start : end + 1]
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from LLM judge.")
    return parsed


class OpenAICompatibleJudge:
    """Zero-SDK OpenAI-compatible LLM judge for claim verification and answer relevancy."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        transport: TransportFn | None = None,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("RAGSCORE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "LLM judge requested, but neither RAGSCORE_API_KEY nor OPENAI_API_KEY is set. "
                "Run without --llm-judge for free offline mode, or export RAGSCORE_API_KEY."
            )
        self.api_key = resolved_key
        self.model = model or os.environ.get("RAGSCORE_MODEL", "gpt-4o-mini")
        raw_base = base_url or os.environ.get("RAGSCORE_BASE_URL", "https://api.openai.com/v1")
        self.base_url = raw_base.rstrip("/")
        self.timeout = timeout
        self._transport = transport or _default_transport

    def _complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = self._transport(url, payload, headers, self.timeout)
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Unexpected response structure from LLM judge.") from exc
        return _extract_json_object(str(content))

    def judge_claims(
        self,
        question: str,
        contexts: list[str],
        claims: list[str],
    ) -> list[ClaimVerdict]:
        if not claims:
            return []
        if not contexts:
            return [
                ClaimVerdict(
                    claim=claim,
                    supported=False,
                    score=0.0,
                    reason="No retrieved contexts provided.",
                )
                for claim in claims
            ]

        formatted_ctx = "\n".join(f"[{idx}] {ctx}" for idx, ctx in enumerate(contexts))
        formatted_claims = "\n".join(f"- ({idx}) {claim}" for idx, claim in enumerate(claims))

        system_prompt = (
            "You are a strict RAG faithfulness judge. Check whether each claim is directly "
            "supported by the provided contexts. Return JSON only with key 'verdicts', a list "
            "matching the input claims in order, where each item has: "
            "'supported' (bool), 'score' (float 0..1), 'best_context_index' (int or null), "
            "and 'reason' (short string)."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Contexts:\n{formatted_ctx}\n\n"
            f"Claims:\n{formatted_claims}"
        )

        data = self._complete_json(system_prompt, user_prompt)
        raw_list = data.get("verdicts")
        raw_verdicts = raw_list if isinstance(raw_list, list) else []
        verdicts: list[ClaimVerdict] = []
        for idx, claim in enumerate(claims):
            item = (
                raw_verdicts[idx]
                if idx < len(raw_verdicts) and isinstance(raw_verdicts[idx], dict)
                else {}
            )
            supported = bool(item.get("supported", False))
            raw_score = _safe_float(item.get("score"), 1.0 if supported else 0.0)
            bounded_score = round(min(1.0, max(0.0, raw_score)), 4)
            ctx_idx = item.get("best_context_index")
            valid_idx = (
                ctx_idx
                if isinstance(ctx_idx, int)
                and not isinstance(ctx_idx, bool)
                and 0 <= ctx_idx < len(contexts)
                else None
            )
            default_reason = "Supported by context." if supported else "Unsupported by context."
            reason = str(item.get("reason") or default_reason)
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    supported=supported,
                    score=bounded_score,
                    best_context_index=valid_idx,
                    evidence_span=contexts[valid_idx][:240] if valid_idx is not None else None,
                    reason=reason,
                )
            )
        return verdicts

    def judge_answer_relevancy(self, question: str, answer: str) -> float:
        system_prompt = (
            "You are a strict RAG evaluation judge. Score how directly and completely the "
            "answer addresses the user's question (ignore factual truth; focus on topical and "
            "intent relevance). Return JSON only: {'score': <float between 0.0 and 1.0>}."
        )
        user_prompt = f"Question:\n{question}\n\nAnswer:\n{answer}"
        data = self._complete_json(system_prompt, user_prompt)
        raw_score = _safe_float(data.get("score"), 0.0)
        return round(min(1.0, max(0.0, raw_score)), 4)

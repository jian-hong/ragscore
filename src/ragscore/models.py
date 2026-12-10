"""Pydantic data models for ragscore inputs, claim verdicts, and evaluation reports."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class EvalSample(BaseModel):
    """Single RAG evaluation record matching the ragscore dataset schema."""

    id: str | None = Field(default=None, description="Optional identifier for the sample.")
    question: str = Field(..., description="User query posed to the RAG pipeline.")
    contexts: list[str] = Field(
        default_factory=list,
        description="Retrieved context passages ordered from highest to lowest rank.",
    )
    answer: str = Field(..., description="Model-generated answer to evaluate.")
    gold: str | None = Field(
        default=None,
        description="Optional ground-truth reference answer.",
    )

    @field_validator("question", "answer")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must be a non-empty string.")
        return cleaned

    @field_validator("contexts")
    @classmethod
    def _validate_contexts(cls, value: list[str]) -> list[str]:
        return [chunk.strip() for chunk in value if chunk and chunk.strip()]

    @field_validator("gold")
    @classmethod
    def _normalize_gold(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ClaimVerdict(BaseModel):
    """Verification outcome for a single atomic claim extracted from an answer."""

    claim: str
    supported: bool
    score: float = Field(..., ge=0.0, le=1.0)
    best_context_index: int | None = None
    evidence_span: str | None = None
    reason: str


class SampleScores(BaseModel):
    """Per-sample metric scores bounded to [0.0, 1.0]."""

    faithfulness: float = Field(..., ge=0.0, le=1.0)
    groundedness: float = Field(..., ge=0.0, le=1.0)
    context_precision: float = Field(..., ge=0.0, le=1.0)
    context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    overall: float = Field(..., ge=0.0, le=1.0)


class SampleResult(BaseModel):
    """Complete evaluation outcome for one RAG sample."""

    index: int
    sample: EvalSample
    abstained: bool = False
    scores: SampleScores
    claims: list[ClaimVerdict] = Field(default_factory=list)
    passed: bool

    @property
    def sample_id(self) -> str:
        return self.sample.id or f"sample-{self.index + 1:02d}"

    @property
    def failing_claims(self) -> list[ClaimVerdict]:
        return [verdict for verdict in self.claims if not verdict.supported]


class AggregateScores(BaseModel):
    """Dataset-level mean metric scores."""

    faithfulness: float = Field(..., ge=0.0, le=1.0)
    groundedness: float = Field(..., ge=0.0, le=1.0)
    context_precision: float = Field(..., ge=0.0, le=1.0)
    context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    overall: float = Field(..., ge=0.0, le=1.0)


class EvalReport(BaseModel):
    """Top-level evaluation report serialized to JSON and rendered to Markdown."""

    dataset_source: str
    judge_mode: str = "offline"
    threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    total_samples: int = Field(..., ge=0)
    passed_samples: int = Field(..., ge=0)
    failed_samples: int = Field(..., ge=0)
    abstained_samples: int = Field(..., ge=0)
    failing_claim_count: int = Field(..., ge=0)
    aggregate: AggregateScores
    results: list[SampleResult] = Field(default_factory=list)

"""Dataset loaders supporting JSONL, JSON, Python iterables, and HuggingFace datasets."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from ragscore.models import EvalSample


def _parse_records(records: Iterable[Mapping[str, Any]], source_label: str) -> list[EvalSample]:
    samples: list[EvalSample] = []
    for idx, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"{source_label} record #{idx} must be a JSON object.")
        try:
            sample = EvalSample.model_validate(dict(record))
        except ValidationError as exc:
            raise ValueError(f"Invalid sample at {source_label} record #{idx}: {exc}") from exc
        samples.append(sample)

    if not samples:
        raise ValueError(f"No evaluation samples found in {source_label}.")
    return samples


def load_samples(source: str | Path | Iterable[Mapping[str, Any]] | Any) -> list[EvalSample]:
    """Load and validate RAG evaluation samples from JSONL, JSON, HF Dataset, or mappings."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {path}")

        if path.is_dir():
            from datasets import load_from_disk  # type: ignore[import-untyped]

            hf_ds = load_from_disk(str(path))
            return _parse_records(
                cast("Iterable[Mapping[str, Any]]", hf_ds),
                str(path),
            )

        suffix = path.suffix.lower()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Dataset file {path} is not valid UTF-8: {exc}") from exc
        if suffix == ".jsonl":
            rows: list[dict[str, Any]] = []
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc.msg}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object at {path}:{line_no}.")
                rows.append(parsed)
            return _parse_records(rows, str(path))

        if suffix == ".json":
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}: {exc.msg}") from exc
            if isinstance(payload, dict):
                for key in ("samples", "data", "items"):
                    if isinstance(payload.get(key), list):
                        payload = payload[key]
                        break
            if not isinstance(payload, list):
                raise ValueError(f"Expected a JSON list of samples in {path}.")
            return _parse_records(payload, str(path))

        raise ValueError(
            f"Unsupported dataset file extension '{suffix}' for {path}. Use .jsonl or .json."
        )

    # Duck-typed support for HuggingFace datasets.Dataset without eager import overhead
    if hasattr(source, "column_names") and hasattr(source, "__iter__"):
        return _parse_records(
            cast("Iterable[Mapping[str, Any]]", source),
            "datasets.Dataset",
        )

    if isinstance(source, Iterable) and not isinstance(source, (str, bytes)):
        return _parse_records(
            cast("Iterable[Mapping[str, Any]]", source),
            "iterable",
        )

    raise TypeError(f"Unsupported dataset source type: {type(source).__name__}")

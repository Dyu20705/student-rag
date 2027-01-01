"""Golden dataset loader and validator for reproducible RAG evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

QueryType = Literal[
    "simple_factual",
    "semantic_variation",
    "multi_hop",
    "unanswerable",
    "ambiguous",
    "conflicting_evidence",
    "time_sensitive",
    "citation_required",
]


@dataclass(frozen=True)
class GoldenExample:
    """Represents a single curated evaluation example with retrieval and citation labels."""

    id: str
    question: str
    query_type: QueryType = "simple_factual"
    answerable: bool = True
    reference_answer: str = ""
    relevant_document_ids: tuple[str, ...] = ()
    relevant_chunk_ids: tuple[str, ...] = ()
    reference_claims: tuple[str, ...] = ()
    expected_citations: tuple[str, ...] = ()
    dataset_version: str = "1.0.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GoldenExample:
        """Parses a JSON object into a validated GoldenExample."""
        return cls(
            id=str(raw["id"]),
            question=str(raw["question"]),
            query_type=raw.get("query_type", "simple_factual"),
            answerable=bool(raw.get("answerable", True)),
            reference_answer=str(raw.get("reference_answer", "")),
            relevant_document_ids=tuple(raw.get("relevant_document_ids", ())),
            relevant_chunk_ids=tuple(raw.get("relevant_chunk_ids", ())),
            reference_claims=tuple(raw.get("reference_claims", ())),
            expected_citations=tuple(raw.get("expected_citations", ())),
            dataset_version=str(raw.get("dataset_version", "1.0.0")),
            metadata=dict(raw.get("metadata", {})),
        )


def load_golden_jsonl(path: str | Path) -> list[GoldenExample]:
    """Loads golden evaluation examples from a UTF-8 JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {file_path}")
    examples: list[GoldenExample] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {file_path}") from exc
            examples.append(GoldenExample.from_dict(raw))
    return examples

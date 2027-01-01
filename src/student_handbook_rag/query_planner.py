"""Adaptive query understanding, anchor preservation, and multi-branch planning."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.documents import Document

from student_handbook_rag.ranking import QueryProcessor, reciprocal_rank_fusion

QueryClass = Literal[
    "simple_factual",
    "technical_terminology",
    "multi_hop",
    "ambiguous",
]

_ACRONYM_EXPANSIONS: dict[str, str] = {
    "qldt": "Quản lý đào tạo",
    "qlđt": "Quản lý đào tạo",
    "bhyt": "Bảo hiểm y tế",
    "ctsv": "Công tác sinh viên",
    "ctđt": "Chương trình đào tạo",
    "đrl": "Điểm rèn luyện",
    "ktx": "Ký túc xá",
    "sv": "sinh viên",
    "utc": "Trường Đại học Giao thông Vận tải",
    "gpa": "điểm trung bình tích lũy",
    "lms": "hệ thống học trực tuyến",
}

_ACRONYM_RE = re.compile(
    r"\b(?:UTC|K\d{2}|GPA|BHYT|CTSV|CTĐT|QLĐT|QLDT|ĐRL|KTX|LMS|SV|[A-F]\+?)\b",
    re.UNICODE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_URL_RE = re.compile(r"https?://\S+|(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?", re.IGNORECASE)
_STRUCTURAL_RE = re.compile(
    r"\b(?:Điều\s+\d+|Chương\s+[IVXLCDM\d]+|Khoản\s+\d+|Mục\s+\d+)\b", re.IGNORECASE
)
_MULTI_HOP_SPLIT_RE = re.compile(
    r"\s*(?:\?\s+|\bvà\b|\bnhư thế nào và\b|\bkhác nhau thế nào\b|;|\bđồng thời\b)\s*",
    re.IGNORECASE,
)
_MULTI_HOP_SIGNALS = (
    " và ",
    "so sánh",
    "khác nhau",
    "đồng thời",
    "những điều kiện nào",
    "cùng với",
    "gồm mấy",
)


@dataclass(frozen=True)
class EvidenceAnchors:
    """Stores critical lexical anchors that query rewriting must preserve."""

    structural_refs: tuple[str, ...]
    numbers: tuple[str, ...]
    acronyms: tuple[str, ...]
    urls: tuple[str, ...]
    exact_tokens: tuple[str, ...]

    @property
    def all_anchors(self) -> tuple[str, ...]:
        """Returns deduplicated anchors in deterministic order."""
        ordered = (
            *self.structural_refs,
            *self.urls,
            *self.acronyms,
            *self.numbers,
            *self.exact_tokens,
        )
        return tuple(dict.fromkeys(a.casefold() for a in ordered if a))


@dataclass(frozen=True)
class QueryPlan:
    """Describes how a query should be normalized, expanded, and retrieved."""

    original_query: str
    normalized_query: str
    query_class: QueryClass
    anchors: EvidenceAnchors
    retrieval_branches: tuple[str, ...]
    subqueries: tuple[str, ...]
    branch_weights: tuple[float, ...]


def extract_evidence_anchors(query: str) -> EvidenceAnchors:
    """Extracts structural references, numbers, acronyms, URLs, and technical tokens."""
    processed = QueryProcessor.process(query)
    text = processed.normalized
    structural = tuple(dict.fromkeys(m.group(0) for m in _STRUCTURAL_RE.finditer(text)))
    numbers = tuple(dict.fromkeys(m.group(0) for m in _NUMBER_RE.finditer(text)))
    acronyms = tuple(dict.fromkeys(m.group(0) for m in _ACRONYM_RE.finditer(text)))
    urls = tuple(dict.fromkeys(m.group(0) for m in _URL_RE.finditer(text)))
    return EvidenceAnchors(
        structural_refs=structural,
        numbers=numbers,
        acronyms=acronyms,
        urls=urls,
        exact_tokens=processed.exact_tokens,
    )


def validate_anchor_preservation(anchors: EvidenceAnchors, candidate_query: str) -> bool:
    """Verifies that a rewritten query retains all extracted evidence anchors."""
    if not candidate_query or not candidate_query.strip():
        return False
    candidate_folded = unicodedata.normalize("NFC", candidate_query).casefold()
    return all(anchor in candidate_folded for anchor in anchors.all_anchors)


def classify_query(normalized_query: str, anchors: EvidenceAnchors) -> QueryClass:
    """Classifies query complexity and evidence needs without LLM overhead."""
    lowered = normalized_query.casefold()
    word_count = len(re.findall(r"\w+", lowered))

    if word_count <= 2 and not anchors.structural_refs and not anchors.urls:
        return "ambiguous"

    has_multi_hop_signal = any(sig in lowered for sig in _MULTI_HOP_SIGNALS)
    question_marks = normalized_query.count("?")
    if has_multi_hop_signal or question_marks >= 2:
        parts = [
            p.strip(" ?.;,")
            for p in _MULTI_HOP_SPLIT_RE.split(normalized_query)
            if p.strip(" ?.;,")
        ]
        if len(parts) >= 2 and all(len(p.split()) >= 2 for p in parts[:2]):
            return "multi_hop"

    if any(acr.casefold() in _ACRONYM_EXPANSIONS for acr in anchors.acronyms) or any(
        token in lowered for token in _ACRONYM_EXPANSIONS
    ):
        return "technical_terminology"

    return "simple_factual"


def _expand_technical_terms(normalized_query: str) -> str | None:
    """Appends canonical Vietnamese expansions for known acronyms while preserving anchors."""
    lowered = normalized_query.casefold()
    expansions: list[str] = []
    for abbr, full_form in _ACRONYM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(abbr)}\b", lowered) and full_form.casefold() not in lowered:
            expansions.append(full_form)
    if not expansions:
        return None
    return f"{normalized_query} ({', '.join(expansions[:3])})"


def _decompose_multi_hop(normalized_query: str, max_subqueries: int = 3) -> tuple[str, ...]:
    """Splits compound questions into bounded subqueries for multi-hop coverage."""
    raw_parts = [p.strip(" ?.;,") for p in _MULTI_HOP_SPLIT_RE.split(normalized_query)]
    subqueries: list[str] = []
    for part in raw_parts:
        if len(part.split()) >= 2 and part not in subqueries:
            subqueries.append(part)
        if len(subqueries) >= max_subqueries:
            break
    return tuple(subqueries)


class AdaptiveQueryPlanner:
    """Plans query normalization, anchor-guarded expansion, and multi-hop routing."""

    def __init__(
        self,
        *,
        max_subqueries: int = 3,
        rewrite_fn: Callable[[str], str] | None = None,
    ):
        if max_subqueries < 1:
            raise ValueError("max_subqueries must be >= 1")
        self.max_subqueries = max_subqueries
        self.rewrite_fn = rewrite_fn

    def plan(self, query: str) -> QueryPlan:
        """Builds a retrieval plan that always preserves the original query branch."""
        processed = QueryProcessor.process(query)
        normalized = processed.normalized
        anchors = extract_evidence_anchors(normalized)

        if not normalized:
            return QueryPlan(
                original_query=query,
                normalized_query="",
                query_class="ambiguous",
                anchors=anchors,
                retrieval_branches=(),
                subqueries=(),
                branch_weights=(),
            )

        q_class = classify_query(normalized, anchors)
        branches: list[str] = [normalized]
        weights: list[float] = [1.0]
        subqueries: tuple[str, ...] = ()

        if q_class == "technical_terminology":
            expanded = _expand_technical_terms(normalized)
            if expanded and validate_anchor_preservation(anchors, expanded):
                branches.append(expanded)
                weights.append(0.75)
        elif q_class == "multi_hop":
            subqueries = _decompose_multi_hop(normalized, max_subqueries=self.max_subqueries)
            for subq in subqueries:
                if subq.casefold() != normalized.casefold():
                    branches.append(subq)
                    weights.append(0.8)
        elif q_class == "ambiguous" and self.rewrite_fn is not None:
            candidate = self.rewrite_fn(normalized)
            if (
                validate_anchor_preservation(anchors, candidate)
                and candidate.casefold() != normalized.casefold()
            ):
                branches.append(candidate)
                weights.append(0.75)
            else:
                expanded = _expand_technical_terms(normalized)
                if expanded and validate_anchor_preservation(anchors, expanded):
                    branches.append(expanded)
                    weights.append(0.7)

        return QueryPlan(
            original_query=query,
            normalized_query=normalized,
            query_class=q_class,
            anchors=anchors,
            retrieval_branches=tuple(branches),
            subqueries=subqueries,
            branch_weights=tuple(weights),
        )

    def execute_retrieval(
        self,
        retriever,
        query: str,
        *,
        k: int,
        rrf_k: int = 60,
    ) -> tuple[QueryPlan, list[tuple[Document, float]]]:
        """Executes planned retrieval branches and fuses results with weighted RRF."""
        plan = self.plan(query)
        if not plan.retrieval_branches:
            return plan, []

        if len(plan.retrieval_branches) == 1:
            return plan, retriever.retrieve(plan.retrieval_branches[0], k=k)

        ranked_lists: list[list[tuple[Document, float]]] = []
        active_weights: list[float] = []
        branch_k = min(10, max(k, k + 2))
        for branch_query, weight in zip(plan.retrieval_branches, plan.branch_weights, strict=True):
            hits = retriever.retrieve(branch_query, k=branch_k)
            if hits:
                ranked_lists.append(hits)
                active_weights.append(weight)

        if not ranked_lists:
            return plan, []
        if len(ranked_lists) == 1:
            return plan, ranked_lists[0][:k]

        fused = reciprocal_rank_fusion(
            ranked_lists,
            weights=active_weights,
            rrf_k=rrf_k,
            top_n=min(10, max(k, len(ranked_lists[0]))),
        )
        return plan, fused

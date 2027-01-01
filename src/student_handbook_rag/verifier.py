"""Claim-level grounding, span attribution, contradiction checks, and abstention."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import PureWindowsPath
from typing import Any, Literal

from langchain_core.documents import Document

VerificationLabel = Literal["supported", "contradicted", "insufficient"]
VerificationDecision = Literal["accept", "retrieve_more", "abstain", "conflict"]

_VI_STOPWORDS = frozenset(
    {
        "là",
        "của",
        "và",
        "các",
        "những",
        "cho",
        "với",
        "trong",
        "tại",
        "theo",
        "được",
        "có",
        "khi",
        "nếu",
        "thì",
        "để",
        "về",
        "từ",
        "đến",
        "hoặc",
        "như",
        "sau",
        "trên",
        "dưới",
        "này",
        "đó",
        "một",
        "sinh",
        "viên",
        "trường",
        "học",
        "phần",
        "sổ",
        "tay",
    }
)

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_NEGATION_RE = re.compile(
    r"\b(?:không\s+được|không\s+vượt\s+quá|không\s+đạt|không\s+có|chưa|cấm|miễn|không)\b",
    re.IGNORECASE,
)
_URL_PROTECT_RE = re.compile(r"https?://[^\s<>\"']+?(?=[.,;:!?]?(?:\s|$))")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _content_tokens(text: str) -> list[str]:
    folded = _normalize_text(text).casefold()
    return [tok for tok in _WORD_RE.findall(folded) if len(tok) >= 2 and tok not in _VI_STOPWORDS]


def _normalize_number(num_str: str) -> str:
    return num_str.replace(",", ".").rstrip("%").strip()


def _extract_numbers(text: str) -> set[str]:
    return {_normalize_number(m.group(0)) for m in _NUMBER_RE.finditer(text)}


def extract_atomic_claims(answer: str) -> list[str]:
    """Decomposes an answer into atomic factual claims while protecting URLs and decimals."""
    clean = _normalize_text(answer)
    if not clean:
        return []

    protected: list[str] = []

    def _mask_url(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"__URL_{len(protected) - 1}__"

    masked = _URL_PROTECT_RE.sub(_mask_url, clean)
    # Protect decimal numbers like 1,0 or 9.5 from sentence splitting.
    masked = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", masked)

    raw_segments = re.split(r"(?:\n+|;\s+|\.\s+|!\s+|\?\s+)", masked)
    claims: list[str] = []
    for seg in raw_segments:
        restored = seg.replace("__DOT__", ".")
        for idx, url in enumerate(protected):
            restored = restored.replace(f"__URL_{idx}__", url)
        restored = re.sub(r"^(?:[+•-]|\d+\.)\s*", "", restored).strip(" .;")
        if len(restored.split()) >= 3:
            claims.append(restored)

    if not claims and clean:
        return [clean]
    return claims


def _split_evidence_spans(text: str) -> list[tuple[int, int, str]]:
    """Splits a chunk into sentence/line spans with exact character offsets."""
    spans: list[tuple[int, int, str]] = []
    for match in re.finditer(r"[^\n.;!?]+(?:[.;!?]|$)", text):
        raw = match.group(0)
        stripped = raw.strip()
        if len(stripped) < 8:
            continue
        start = match.start() + (len(raw) - len(raw.lstrip()))
        end = start + len(stripped)
        spans.append((start, end, stripped))
    if not spans and text.strip():
        stripped = text.strip()
        start = text.find(stripped)
        spans.append((max(0, start), max(0, start) + len(stripped), stripped))
    return spans


@dataclass(frozen=True)
class EvidenceSpan:
    """Points to an exact substring inside a retrieved chunk for span-level citation."""

    document_id: str
    chunk_id: str
    span_start: int
    span_end: int
    text: str


@dataclass(frozen=True)
class ClaimVerification:
    """Captures the verification outcome for a single atomic claim."""

    claim_id: str
    text: str
    evidence: tuple[EvidenceSpan, ...]
    label: VerificationLabel
    score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes the claim record into the standard traceable JSON structure."""
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "evidence": [
                {
                    "document_id": ev.document_id,
                    "chunk_id": ev.chunk_id,
                    "span_start": ev.span_start,
                    "span_end": ev.span_end,
                }
                for ev in self.evidence
            ],
            "verification": {
                "label": self.label,
                "score": round(self.score, 4),
                "reason": self.reason,
            },
        }


@dataclass(frozen=True)
class VerificationResult:
    """Aggregates claim-level verification results and the abstention decision."""

    claims: tuple[ClaimVerification, ...]
    decision: VerificationDecision
    should_abstain: bool
    has_conflict: bool
    supported_ratio: float
    conflict_details: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """Returns compact verification telemetry for diagnostics and evaluation."""
        return {
            "decision": self.decision,
            "should_abstain": self.should_abstain,
            "has_conflict": self.has_conflict,
            "supported_ratio": round(self.supported_ratio, 4),
            "claim_count": len(self.claims),
            "supported_count": sum(1 for c in self.claims if c.label == "supported"),
            "contradicted_count": sum(1 for c in self.claims if c.label == "contradicted"),
            "insufficient_count": sum(1 for c in self.claims if c.label == "insufficient"),
            "conflict_details": list(self.conflict_details),
        }


class ClaimVerifier:
    """Verifies atomic claims against retrieved evidence spans and detects conflicts."""

    def __init__(self, *, support_threshold: float = 0.45, strict_abstention: bool = False):
        self.support_threshold = support_threshold
        self.strict_abstention = strict_abstention

    def _find_best_span(
        self, claim: str, docs: list[Document]
    ) -> tuple[EvidenceSpan | None, float]:
        claim_tokens = set(_content_tokens(claim))
        claim_nums = _extract_numbers(claim)
        best_span: EvidenceSpan | None = None
        best_score = -1.0

        for doc in docs:
            text = doc.page_content or ""
            doc_id = PureWindowsPath(doc.metadata.get("document", "sotaysvk67.pdf")).name
            chunk_id = str(doc.metadata.get("chunk_id", ""))
            for start, end, span_text in _split_evidence_spans(text):
                span_tokens = set(_content_tokens(span_text))
                if not claim_tokens and not claim_nums:
                    continue
                tok_overlap = (
                    len(claim_tokens & span_tokens) / max(1, len(claim_tokens))
                    if claim_tokens
                    else 0.0
                )
                span_nums = _extract_numbers(span_text)
                num_overlap = (
                    len(claim_nums & span_nums) / max(1, len(claim_nums)) if claim_nums else 0.0
                )
                combined = 0.75 * tok_overlap + 0.25 * num_overlap if claim_nums else tok_overlap
                if combined > best_score:
                    best_score = combined
                    best_span = EvidenceSpan(
                        document_id=doc_id,
                        chunk_id=chunk_id,
                        span_start=start,
                        span_end=end,
                        text=span_text,
                    )
        return best_span, max(0.0, best_score)

    @staticmethod
    def _check_contradiction(
        claim: str,
        span_text: str,
        overlap_score: float,
        all_evidence_nums: set[str],
    ) -> str | None:
        if overlap_score < 0.30:
            return None
        claim_neg = bool(_NEGATION_RE.search(claim))
        span_neg = bool(_NEGATION_RE.search(span_text))
        if claim_neg != span_neg and overlap_score >= 0.50:
            return "negation_polarity_mismatch"

        claim_nums = _extract_numbers(claim)
        span_nums = _extract_numbers(span_text)
        # Flag numeric mismatch only when a claimed number is absent from all cited evidence
        # while the best-matching span carries a different number on the same topic.
        if claim_nums and span_nums and not (claim_nums <= all_evidence_nums):
            return "numeric_mismatch"
        return None

    @staticmethod
    def detect_conflicts(docs: list[Document]) -> tuple[str, ...]:
        """Detects potential numeric contradictions across retrieved chunks."""
        if len(docs) < 2:
            return ()
        conflicts: list[str] = []
        chunk_profiles: list[tuple[str, set[str], set[str]]] = []
        for doc in docs:
            cid = str(doc.metadata.get("chunk_id", ""))
            toks = set(_content_tokens(doc.page_content))
            nums = _extract_numbers(doc.page_content)
            if toks and nums:
                chunk_profiles.append((cid, toks, nums))

        for i in range(len(chunk_profiles)):
            cid_a, toks_a, nums_a = chunk_profiles[i]
            for j in range(i + 1, len(chunk_profiles)):
                cid_b, toks_b, nums_b = chunk_profiles[j]
                union = len(toks_a | toks_b)
                sim = len(toks_a & toks_b) / union if union else 0.0
                if sim >= 0.55 and nums_a != nums_b and not (nums_a <= nums_b or nums_b <= nums_a):
                    conflicts.append(f"{cid_a} vs {cid_b}")
        return tuple(conflicts[:5])

    def _verify_claim(
        self,
        claim_id: str,
        claim_text: str,
        search_docs: list[Document],
        all_evidence_nums: set[str],
        all_evidence_tokens: set[str],
    ) -> ClaimVerification:
        span, span_score = self._find_best_span(claim_text, search_docs)
        if span is None:
            return ClaimVerification(
                claim_id=claim_id,
                text=claim_text,
                evidence=(),
                label="insufficient",
                score=0.0,
                reason="no_matching_evidence_span",
            )

        contradiction_reason = self._check_contradiction(
            claim_text, span.text, span_score, all_evidence_nums
        )
        if contradiction_reason is not None:
            return ClaimVerification(
                claim_id=claim_id,
                text=claim_text,
                evidence=(span,),
                label="contradicted",
                score=round(1.0 - span_score, 4),
                reason=contradiction_reason,
            )

        claim_nums = _extract_numbers(claim_text)
        if claim_nums and not (claim_nums <= all_evidence_nums):
            return ClaimVerification(
                claim_id=claim_id,
                text=claim_text,
                evidence=(span,),
                label="insufficient",
                score=round(min(span_score, 0.35), 4),
                reason="unverified_numeric_value",
            )

        # Support multi-span claims (e.g. cross-page lists) via union coverage across cited docs.
        claim_tokens = set(_content_tokens(claim_text))
        union_overlap = (
            len(claim_tokens & all_evidence_tokens) / max(1, len(claim_tokens))
            if claim_tokens
            else 0.0
        )
        effective_score = max(span_score, union_overlap)
        if effective_score >= self.support_threshold:
            return ClaimVerification(
                claim_id=claim_id,
                text=claim_text,
                evidence=(span,),
                label="supported",
                score=round(min(0.99, effective_score), 4),
                reason="entailed_by_evidence_span",
            )
        return ClaimVerification(
            claim_id=claim_id,
            text=claim_text,
            evidence=(span,),
            label="insufficient",
            score=round(effective_score, 4),
            reason="low_evidence_support",
        )

    def _decide_outcome(
        self, verified_claims: list[ClaimVerification], conflicts: tuple[str, ...]
    ) -> tuple[VerificationDecision, bool, float]:
        supported_count = sum(1 for c in verified_claims if c.label == "supported")
        contradicted_count = sum(1 for c in verified_claims if c.label == "contradicted")
        has_unverified_numbers = any(
            c.reason == "unverified_numeric_value" for c in verified_claims
        )
        supported_ratio = supported_count / len(verified_claims)

        if contradicted_count > 0:
            return ("conflict" if conflicts else "abstain"), True, supported_ratio
        if has_unverified_numbers:
            return "retrieve_more", True, supported_ratio
        if supported_count == 0 or supported_ratio < 0.5:
            decision: VerificationDecision = "retrieve_more" if self.strict_abstention else "accept"
            return decision, self.strict_abstention, supported_ratio
        return "accept", False, supported_ratio

    def verify_answer(
        self,
        answer: str,
        evidence_docs: list[Document],
        *,
        all_retrieved_docs: list[Document] | None = None,
    ) -> VerificationResult:
        """Verifies atomic claims in an answer against cited and retrieved evidence."""
        claims_text = extract_atomic_claims(answer)
        search_docs = evidence_docs if evidence_docs else (all_retrieved_docs or [])
        if not claims_text or not search_docs:
            return VerificationResult(
                claims=(),
                decision="abstain",
                should_abstain=True,
                has_conflict=False,
                supported_ratio=0.0,
                conflict_details=(),
            )

        all_evidence_nums = set().union(*(_extract_numbers(d.page_content) for d in search_docs))
        all_evidence_tokens = set().union(*(_content_tokens(d.page_content) for d in search_docs))

        verified_claims = [
            self._verify_claim(
                f"claim_{idx:03d}", claim_text, search_docs, all_evidence_nums, all_evidence_tokens
            )
            for idx, claim_text in enumerate(claims_text, start=1)
        ]
        conflicts = self.detect_conflicts(all_retrieved_docs or search_docs)
        decision, should_abstain, supported_ratio = self._decide_outcome(verified_claims, conflicts)

        return VerificationResult(
            claims=tuple(verified_claims),
            decision=decision,
            should_abstain=should_abstain,
            has_conflict=bool(conflicts),
            supported_ratio=supported_ratio,
            conflict_details=conflicts,
        )

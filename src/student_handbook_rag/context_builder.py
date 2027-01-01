"""Evidence-aware context construction with token budget, deduplication, and ordering."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from langchain_core.documents import Document

from student_handbook_rag.chunking import estimate_tokens
from student_handbook_rag.query_planner import QueryPlan

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CONDITION_RE = re.compile(
    r"\b(?:trừ trường hợp|ngoại lệ|không được|không vượt quá|tối đa|tối thiểu|điều kiện|bắt buộc|chỉ khi)\b",
    re.IGNORECASE,
)


def _tokenize_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(unicodedata.normalize("NFC", text).casefold()))


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union_len = len(a | b)
    return len(a & b) / union_len if union_len else 0.0


@dataclass(frozen=True)
class ContextSelectionResult:
    """Holds the result of budget-aware evidence selection and context ordering."""

    selected_docs: list[tuple[Document, float]]
    context_text: str
    token_budget: int
    tokens_used: int
    duplicates_removed: int
    coverage_ratio: float


def is_continuation_chunk(prev_doc: Document, curr_doc: Document) -> bool:
    """Returns True when curr_doc is a bullet-list continuation on the next page."""
    prev_meta = prev_doc.metadata
    curr_meta = curr_doc.metadata
    prev_idx = prev_meta.get("chunk_index")
    curr_idx = curr_meta.get("chunk_index")
    prev_page = prev_meta.get("page")
    curr_page = curr_meta.get("page")
    return (
        isinstance(prev_idx, int)
        and isinstance(curr_idx, int)
        and curr_idx == prev_idx + 1
        and isinstance(prev_page, int)
        and isinstance(curr_page, int)
        and curr_page == prev_page + 1
        and curr_meta.get("source", curr_meta.get("document"))
        == prev_meta.get("source", prev_meta.get("document"))
        and bool(re.match(r"^[+•-]\s", curr_doc.page_content.lstrip()))
    )


def format_context_blocks(scored_docs: list[tuple[Document, float]]) -> str:
    """Formats selected chunks into structured context blocks with continuation tags."""
    if not scored_docs:
        return ""
    context_parts: list[str] = []
    for idx, (doc, _score) in enumerate(scored_docs, start=1):
        meta = doc.metadata
        doc_name = meta.get("document", "sotaysvk67.pdf")
        page = meta.get("page", "N/A")
        book_page = meta.get("book_page", "N/A")
        chunk_id = meta.get("chunk_id", f"c_{idx}")

        header = (
            f"--- [ĐOẠN {idx}] Tài liệu: {doc_name} | Trang PDF: {page} "
            f"(Trang in: {book_page}) | ID: {chunk_id} ---"
        )
        if idx > 1 and is_continuation_chunk(scored_docs[idx - 2][0], doc):
            previous_id = scored_docs[idx - 2][0].metadata.get("chunk_id")
            header += f"\nTIẾP NỐI DANH SÁCH từ ID: {previous_id}."
        context_parts.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n".join(context_parts)


class EvidenceContextBuilder:
    """Selects, deduplicates, and orders retrieved chunks within an explicit token budget."""

    def __init__(
        self,
        *,
        context_window_tokens: int = 8192,
        system_reserve_tokens: int = 650,
        output_reserve_tokens: int = 768,
        safety_margin_tokens: int = 256,
        dedup_threshold: float = 0.82,
        coverage_weight: float = 0.35,
        redundancy_penalty: float = 0.30,
    ):
        self.context_window_tokens = context_window_tokens
        self.system_reserve_tokens = system_reserve_tokens
        self.output_reserve_tokens = output_reserve_tokens
        self.safety_margin_tokens = safety_margin_tokens
        self.dedup_threshold = dedup_threshold
        self.coverage_weight = coverage_weight
        self.redundancy_penalty = redundancy_penalty

    def compute_token_budget(self, query: str) -> int:
        """Computes remaining token budget for retrieved evidence."""
        query_tokens = estimate_tokens(query)
        budget = (
            self.context_window_tokens
            - self.system_reserve_tokens
            - query_tokens
            - self.output_reserve_tokens
            - self.safety_margin_tokens
        )
        return max(512, budget)

    def _deduplicate_candidates(
        self, candidates: list[tuple[Document, float]]
    ) -> tuple[list[tuple[Document, float, float, set[str], int]], int]:
        unique_candidates: list[tuple[Document, float, float, set[str], int]] = []
        seen_ids: set[str] = set()
        duplicates_removed = 0

        for idx, (doc, score) in enumerate(candidates):
            text = (doc.page_content or "").strip()
            if not text:
                continue
            cid = str(doc.metadata.get("chunk_id") or f"anon_{idx}")
            if cid in seen_ids:
                duplicates_removed += 1
                continue

            tokens_set = _tokenize_set(text)
            if any(
                _jaccard_similarity(tokens_set, existing_set) >= self.dedup_threshold
                for _, _, _, existing_set, _ in unique_candidates
            ):
                duplicates_removed += 1
                continue

            seen_ids.add(cid)
            chunk_tokens = estimate_tokens(text) + 32  # Include header overhead
            base_rel = 1.0 / (1.0 + idx * 0.25)
            norm_rel = max(base_rel, min(1.0, float(score)) if score <= 1.0 else base_rel)
            unique_candidates.append((doc, float(score), norm_rel, tokens_set, chunk_tokens))

        return unique_candidates, duplicates_removed

    @staticmethod
    def _extract_target_units(query_plan: QueryPlan) -> set[str]:
        target_units = set(query_plan.anchors.all_anchors)
        for subq in query_plan.subqueries:
            target_units.update(tok for tok in _tokenize_set(subq) if len(tok) >= 3)
        if not target_units:
            target_units = {t for t in _tokenize_set(query_plan.normalized_query) if len(t) >= 3}
        return target_units

    def _select_within_budget(
        self,
        unique_candidates: list[tuple[Document, float, float, set[str], int]],
        target_units: set[str],
        budget: int,
    ) -> tuple[list[tuple[Document, float, float, set[str], int]], int, set[str]]:
        covered_units: set[str] = set()
        selected_items: list[tuple[Document, float, float, set[str], int]] = []
        remaining = list(unique_candidates)
        tokens_used = 0

        while remaining:
            best_idx = -1
            best_utility = -1e9
            for idx, (doc, _orig_score, base_rel, tok_set, tok_cost) in enumerate(remaining):
                if selected_items and tokens_used + tok_cost > budget:
                    continue
                doc_lower = doc.page_content.casefold()
                new_cov = sum(1 for unit in target_units - covered_units if unit in doc_lower)
                cov_gain = (new_cov / max(1, len(target_units))) if target_units else 0.0
                max_sim = max(
                    (_jaccard_similarity(tok_set, s[3]) for s in selected_items),
                    default=0.0,
                )
                utility = (
                    base_rel + self.coverage_weight * cov_gain - self.redundancy_penalty * max_sim
                )
                if utility > best_utility:
                    best_utility = utility
                    best_idx = idx

            if best_idx < 0:
                break

            chosen = remaining.pop(best_idx)
            selected_items.append(chosen)
            tokens_used += chosen[4]
            chosen_lower = chosen[0].page_content.casefold()
            covered_units.update(unit for unit in target_units if unit in chosen_lower)

        return selected_items, tokens_used, covered_units

    def build(
        self,
        candidates: list[tuple[Document, float]],
        query_plan: QueryPlan,
    ) -> ContextSelectionResult:
        """Filters duplicates, selects evidence under token budget, and orders context."""
        budget = self.compute_token_budget(query_plan.normalized_query)
        if not candidates:
            return ContextSelectionResult(
                selected_docs=[],
                context_text="",
                token_budget=budget,
                tokens_used=0,
                duplicates_removed=0,
                coverage_ratio=0.0,
            )

        unique_candidates, duplicates_removed = self._deduplicate_candidates(candidates)
        target_units = self._extract_target_units(query_plan)
        selected_items, tokens_used, covered_units = self._select_within_budget(
            unique_candidates, target_units, budget
        )
        ordered_docs = self._order_selected(selected_items, query_plan)
        coverage_ratio = (len(covered_units) / len(target_units)) if target_units else 1.0

        return ContextSelectionResult(
            selected_docs=ordered_docs,
            context_text=format_context_blocks(ordered_docs),
            token_budget=budget,
            tokens_used=tokens_used,
            duplicates_removed=duplicates_removed,
            coverage_ratio=round(coverage_ratio, 4),
        )

    def _order_selected(
        self,
        selected_items: list[tuple[Document, float, float, set[str], int]],
        query_plan: QueryPlan,
    ) -> list[tuple[Document, float]]:
        if len(selected_items) <= 1:
            return [(doc, score) for doc, score, _, _, _ in selected_items]

        anchors = query_plan.anchors.all_anchors
        direct: list[tuple[Document, float]] = []
        supporting: list[tuple[Document, float]] = []
        conditional: list[tuple[Document, float]] = []

        for doc, score, _, _, _ in selected_items:
            text = doc.page_content
            lowered = text.casefold()
            has_anchor = any(a in lowered for a in anchors) if anchors else True
            has_condition = bool(_CONDITION_RE.search(text))
            if has_anchor and not has_condition:
                direct.append((doc, score))
            elif has_condition and not has_anchor:
                conditional.append((doc, score))
            else:
                supporting.append((doc, score))

        repaired: list[tuple[Document, float]] = []
        pending = direct + supporting + conditional
        while pending:
            curr = pending.pop(0)
            repaired.append(curr)
            for idx, candidate in enumerate(pending):
                if is_continuation_chunk(curr[0], candidate[0]):
                    repaired.append(pending.pop(idx))
                    break
        return repaired

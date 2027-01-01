"""In-process observability metrics aggregator for latency, tokens, and failures (P0.3)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from student_handbook_rag.evaluation.metrics.system import percentile


@dataclass
class ObservabilityMetrics:
    """Aggregates stage latencies, token counts, and security/failure counters."""

    stage_latencies_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    empty_retrieval_count: int = 0
    authz_failure_count: int = 0
    injection_blocked_count: int = 0
    generation_failure_count: int = 0

    def record_stage_latency(self, stage: str, duration_ms: float) -> None:
        """Records a stage latency observation in milliseconds."""
        self.stage_latencies_ms[stage].append(duration_ms)

    def record_tokens(self, input_tokens: int, output_tokens: int) -> None:
        """Accumulates input and output token counts."""
        self.total_input_tokens += max(0, input_tokens)
        self.total_output_tokens += max(0, output_tokens)

    def summary(self) -> dict[str, object]:
        """Returns p50/p95/p99 per stage alongside token and failure counters."""
        latency_summary = {
            stage: {
                "count": len(vals),
                "p50_ms": round(percentile(vals, 50), 3),
                "p95_ms": round(percentile(vals, 95), 3),
                "p99_ms": round(percentile(vals, 99), 3),
            }
            for stage, vals in self.stage_latencies_ms.items()
        }
        return {
            "stage_latencies": latency_summary,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "empty_retrieval_count": self.empty_retrieval_count,
            "authz_failure_count": self.authz_failure_count,
            "injection_blocked_count": self.injection_blocked_count,
            "generation_failure_count": self.generation_failure_count,
        }

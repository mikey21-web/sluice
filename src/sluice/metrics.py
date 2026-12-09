"""Serving metrics and Prometheus exposition."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Sequence

from sluice.models import GenerationRequest


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


class Metrics:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.submitted = 0
        self.rejected = 0
        self.completed = 0
        self.cancelled = 0
        self.prompt_tokens = 0
        self.generated_tokens = 0
        self.ttft_ms: List[float] = []
        self.tpot_ms: List[float] = []
        self.queue_ms: List[float] = []
        self.batch_sizes: List[int] = []

    def on_submit(self) -> None:
        self.submitted += 1

    def on_reject(self) -> None:
        self.rejected += 1

    def on_admit(self, request: GenerationRequest, now: float) -> None:
        self.queue_ms.append((now - request.arrival) * 1000.0)
        self.prompt_tokens += len(request.prompt_tokens)

    def on_token(self, request: GenerationRequest) -> None:
        self.generated_tokens += 1
        if len(request.generated) == 1 and request.first_token_at is not None:
            self.ttft_ms.append((request.first_token_at - request.arrival) * 1000.0)

    def on_finish(self, request: GenerationRequest) -> None:
        self.completed += 1
        if request.first_token_at is not None and request.finished_at is not None:
            tokens = max(1, len(request.generated) - 1)
            self.tpot_ms.append((request.finished_at - request.first_token_at) * 1000.0 / tokens)

    def on_cancel(self) -> None:
        self.cancelled += 1

    def on_batch(self, size: int) -> None:
        self.batch_sizes.append(size)

    def snapshot(self) -> Dict[str, Any]:
        uptime = max(time.monotonic() - self.started, 1e-9)
        return {
            "uptime_s": round(uptime, 3),
            "requests_submitted": self.submitted,
            "requests_completed": self.completed,
            "requests_cancelled": self.cancelled,
            "requests_rejected": self.rejected,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "tokens_per_second": round(self.generated_tokens / uptime, 3),
            "ttft_p50_ms": round(percentile(self.ttft_ms, 0.50), 3),
            "ttft_p95_ms": round(percentile(self.ttft_ms, 0.95), 3),
            "tpot_p50_ms": round(percentile(self.tpot_ms, 0.50), 3),
            "tpot_p95_ms": round(percentile(self.tpot_ms, 0.95), 3),
            "queue_p95_ms": round(percentile(self.queue_ms, 0.95), 3),
            "avg_batch_size": round(sum(self.batch_sizes) / max(1, len(self.batch_sizes)), 3),
            "max_batch_size": max(self.batch_sizes, default=0),
        }

    def prometheus(self) -> str:
        snap = self.snapshot()
        counters = [
            ("sluice_requests_submitted_total", snap["requests_submitted"]),
            ("sluice_requests_completed_total", snap["requests_completed"]),
            ("sluice_requests_cancelled_total", snap["requests_cancelled"]),
            ("sluice_requests_rejected_total", snap["requests_rejected"]),
            ("sluice_prompt_tokens_total", snap["prompt_tokens"]),
            ("sluice_generated_tokens_total", snap["generated_tokens"]),
        ]
        gauges = [
            ("sluice_tokens_per_second", snap["tokens_per_second"]),
            ("sluice_ttft_p50_ms", snap["ttft_p50_ms"]),
            ("sluice_ttft_p95_ms", snap["ttft_p95_ms"]),
            ("sluice_tpot_p50_ms", snap["tpot_p50_ms"]),
            ("sluice_tpot_p95_ms", snap["tpot_p95_ms"]),
            ("sluice_queue_p95_ms", snap["queue_p95_ms"]),
            ("sluice_avg_batch_size", snap["avg_batch_size"]),
        ]
        lines = []
        for name, value in counters:
            lines.append(f"# TYPE {name} counter")
            lines.append(f"{name} {value}")
        for name, value in gauges:
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value}")
        return "\n".join(lines) + "\n"

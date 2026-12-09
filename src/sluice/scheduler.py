"""Continuous-batching scheduler."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

from sluice.kv_cache import OutOfKVError, PagedKVCache
from sluice.models import GenerationRequest


@dataclass(frozen=True)
class BatchEntry:
    request: GenerationRequest
    phase: str  # prefill | decode
    tokens: int


class ContinuousBatchScheduler:
    def __init__(
        self,
        kv_cache: PagedKVCache,
        *,
        max_batch_size: int = 8,
        max_batch_tokens: int = 512,
        max_prefill_per_step: int = 256,
    ) -> None:
        self.kv_cache = kv_cache
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.max_prefill_per_step = max_prefill_per_step
        self.waiting: Deque[GenerationRequest] = deque()
        self.running: List[GenerationRequest] = []

    @property
    def waiting_count(self) -> int:
        return len(self.waiting)

    @property
    def running_count(self) -> int:
        return len(self.running)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def enqueue(self, request: GenerationRequest) -> None:
        self.waiting.append(request)

    def admit(self, now: float) -> List[GenerationRequest]:
        admitted: List[GenerationRequest] = []
        while self.waiting and len(self.running) < self.max_batch_size:
            request = self.waiting[0]
            try:
                allocation = self.kv_cache.allocate(
                    request.id,
                    request.prompt_tokens,
                    request.total_token_capacity(),
                )
            except OutOfKVError:
                break
            self.waiting.popleft()
            request.status = "running"
            request.started_at = now
            request.kv_blocks = list(allocation.blocks)
            request.cached_tokens = allocation.cached_tokens
            request.prefill_remaining = len(request.prompt_tokens)
            request.prefilled = request.prefill_remaining == 0
            self.running.append(request)
            admitted.append(request)
        return admitted

    def plan(self) -> List[BatchEntry]:
        budget = self.max_batch_tokens
        entries: List[BatchEntry] = []

        # Decodes first: protects TPOT for requests already producing tokens.
        decodes = sorted(
            (request for request in self.running if request.prefilled),
            key=lambda request: (-request.priority, request.arrival),
        )
        for request in decodes:
            if budget < 1:
                break
            entries.append(BatchEntry(request, "decode", 1))
            budget -= 1

        # Then chunked prefill with whatever budget remains.
        prefills = sorted(
            (request for request in self.running if not request.prefilled),
            key=lambda request: (-request.priority, request.arrival),
        )
        for request in prefills:
            if budget < 1:
                break
            tokens = min(request.prefill_remaining, self.max_prefill_per_step, budget)
            if tokens <= 0:
                continue
            entries.append(BatchEntry(request, "prefill", tokens))
            budget -= tokens
        return entries

    def complete(
        self,
        plan: List[BatchEntry],
        token_fn: Callable[[GenerationRequest], str],
    ) -> Tuple[List[Tuple[GenerationRequest, str]], List[GenerationRequest]]:
        events: List[Tuple[GenerationRequest, str]] = []
        finished: List[GenerationRequest] = []
        for entry in plan:
            request = entry.request
            if request.status != "running":
                continue
            if entry.phase == "prefill":
                request.prefill_remaining = max(0, request.prefill_remaining - entry.tokens)
                if request.prefill_remaining == 0:
                    request.prefilled = True
                continue
            token = token_fn(request)
            request.generated.append(token)
            events.append((request, token))
            if token == "<eos>":
                request.finish_reason = "stop"
            elif len(request.generated) >= request.max_tokens:
                request.finish_reason = "length"
            if request.finish_reason:
                request.status = "finished"
                finished.append(request)

        for request in finished:
            if request in self.running:
                self.running.remove(request)
            self.kv_cache.free(request.id)
        return events, finished

    def cancel(self, request_id: str) -> Optional[GenerationRequest]:
        for request in list(self.waiting):
            if request.id == request_id:
                self.waiting.remove(request)
                request.status = "cancelled"
                request.finish_reason = "cancelled"
                return request
        for request in list(self.running):
            if request.id == request_id:
                self.running.remove(request)
                self.kv_cache.free(request.id)
                request.status = "cancelled"
                request.finish_reason = "cancelled"
                return request
        return None

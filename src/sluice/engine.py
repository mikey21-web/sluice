"""Async serving engine: scheduler loop, streaming handles, cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sluice.backend import MockBackend
from sluice.metrics import Metrics
from sluice.models import GenerationRequest, TokenEvent
from sluice.scheduler import ContinuousBatchScheduler

TOKEN = re.compile(r"[A-Za-z0-9_]+")


class BackpressureError(Exception):
    """Raised when the waiting + running queue is full."""


@dataclass
class Handle:
    request: GenerationRequest
    queue: asyncio.Queue[Optional[TokenEvent]]

    def __aiter__(self) -> "Handle":
        return self

    async def __anext__(self) -> TokenEvent:
        event = await self.queue.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def collect(self) -> List[TokenEvent]:
        events: List[TokenEvent] = []
        async for event in self:
            events.append(event)
        return events


class Engine:
    def __init__(
        self,
        scheduler: ContinuousBatchScheduler,
        backend: MockBackend,
        metrics: Optional[Metrics] = None,
        *,
        max_queue: int = 128,
    ) -> None:
        self.scheduler = scheduler
        self.backend = backend
        self.metrics = metrics or Metrics()
        self.max_queue = max_queue
        self._handles: Dict[str, Handle] = {}
        self._task: Optional[asyncio.Task[None]] = None
        self._stopped = False

    async def start(self) -> None:
        if self._task is None:
            self._stopped = False
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stopped = True
        for request_id in list(self._handles):
            self.cancel(request_id)
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def submit(self, prompt: str, max_tokens: int = 64, priority: int = 0) -> Handle:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.scheduler.waiting_count + self.scheduler.running_count >= self.max_queue:
            self.metrics.on_reject()
            raise BackpressureError("serving queue is full")
        request = GenerationRequest(
            prompt=prompt,
            max_tokens=max_tokens,
            priority=priority,
            prompt_tokens=TOKEN.findall(prompt),
        )
        handle = Handle(request, asyncio.Queue())
        self._handles[request.id] = handle
        self.scheduler.enqueue(request)
        self.metrics.on_submit()
        return handle

    def cancel(self, request_id: str) -> None:
        request = self.scheduler.cancel(request_id)
        handle = self._handles.pop(request_id, None)
        if request is not None and handle is not None:
            self.metrics.on_cancel()
            handle.queue.put_nowait(
                TokenEvent(request.id, "", len(request.generated), finish_reason="cancelled")
            )
            handle.queue.put_nowait(None)

    def stats(self) -> Dict[str, Any]:
        return {
            **self.metrics.snapshot(),
            "waiting": self.scheduler.waiting_count,
            "running": self.scheduler.running_count,
            "kv": self.scheduler.kv_cache.stats(),
        }

    async def _loop(self) -> None:
        while not self._stopped:
            now = time.monotonic()
            for request in self.scheduler.admit(now):
                self.metrics.on_admit(request, now)
            plan = self.scheduler.plan()
            if not plan:
                await asyncio.sleep(0.001)
                continue
            prefill_tokens = sum(entry.tokens for entry in plan if entry.phase == "prefill")
            decode_tokens = sum(entry.tokens for entry in plan if entry.phase == "decode")
            self.metrics.on_batch(len(plan))
            await self.backend.step(
                batch_size=len(plan),
                prefill_tokens=prefill_tokens,
                decode_tokens=decode_tokens,
            )
            events, finished = self.scheduler.complete(plan, self.backend.token)
            for request, token in events:
                if request.first_token_at is None:
                    request.first_token_at = time.monotonic()
                self.metrics.on_token(request)
                handle = self._handles.get(request.id)
                if handle is not None:
                    handle.queue.put_nowait(
                        TokenEvent(request.id, token, len(request.generated) - 1)
                    )
            for request in finished:
                request.finished_at = time.monotonic()
                self.metrics.on_finish(request)
                handle = self._handles.pop(request.id, None)
                if handle is not None:
                    handle.queue.put_nowait(
                        TokenEvent(
                            request.id,
                            "",
                            len(request.generated),
                            finish_reason=request.finish_reason or "stop",
                        )
                    )
                    handle.queue.put_nowait(None)
            await asyncio.sleep(0)

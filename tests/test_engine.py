import asyncio

import pytest

from sluice.backend import MockBackend
from sluice.engine import BackpressureError, Engine
from sluice.kv_cache import PagedKVCache
from sluice.metrics import Metrics
from sluice.scheduler import ContinuousBatchScheduler


def _engine(*, max_batch: int = 4, max_queue: int = 128, latency: float = 0.0) -> Engine:
    return Engine(
        ContinuousBatchScheduler(
            PagedKVCache(num_blocks=256, block_size=4),
            max_batch_size=max_batch,
            max_batch_tokens=64,
        ),
        MockBackend(
            base_latency_s=0.0,
            prefill_per_token_s=0.0,
            decode_step_s=latency,
            per_decode_request_s=0.0,
        ),
        Metrics(),
        max_queue=max_queue,
    )


def test_streams_tokens_and_finishes() -> None:
    async def scenario() -> list:
        engine = _engine()
        await engine.start()
        try:
            handle = engine.submit("hello world", max_tokens=5)
            return await handle.collect()
        finally:
            await engine.stop()

    events = asyncio.run(scenario())
    tokens = [event for event in events if event.token]
    assert len(tokens) == 5
    assert events[-1].finish_reason == "length"


def test_cancellation_emits_terminal_event() -> None:
    async def scenario() -> list:
        engine = _engine(latency=0.01)
        await engine.start()
        try:
            handle = engine.submit("hello world", max_tokens=100)
            await asyncio.sleep(0)
            engine.cancel(handle.request.id)
            return await handle.collect()
        finally:
            await engine.stop()

    events = asyncio.run(scenario())
    assert any(event.finish_reason == "cancelled" for event in events)


def test_backpressure_rejects_when_full() -> None:
    async def scenario() -> None:
        engine = _engine(max_queue=1, latency=0.05)
        await engine.start()
        try:
            engine.submit("first", max_tokens=10)
            with pytest.raises(BackpressureError):
                engine.submit("second", max_tokens=10)
        finally:
            await engine.stop()

    asyncio.run(scenario())


def test_prefix_cache_hit_between_concurrent_requests() -> None:
    async def scenario() -> dict:
        engine = _engine()
        await engine.start()
        try:
            prompt = " ".join(f"token{index}" for index in range(20))
            first = engine.submit(prompt, max_tokens=2)
            second = engine.submit(prompt, max_tokens=2)
            await asyncio.gather(first.collect(), second.collect())
            return engine.stats()
        finally:
            await engine.stop()

    stats = asyncio.run(scenario())
    assert stats["kv"]["prefix_hits"] >= 1
    assert stats["requests_completed"] == 2

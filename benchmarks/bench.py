"""Benchmark batching efficiency: max_batch=1 vs max_batch=16."""

from __future__ import annotations

import asyncio
import json

from sluice.api import default_engine


async def run_scenario(max_batch_size: int, requests: int = 120) -> dict:
    engine = default_engine(
        max_batch_size=max_batch_size,
        max_batch_tokens=2048,
        num_blocks=8192,
        block_size=16,
        step_latency_s=0.001,
        max_queue=1000,
    )
    await engine.start()
    try:
        shared = "shared context " * 40
        handles = [
            engine.submit(f"{shared} question {index % 20}", max_tokens=24)
            for index in range(requests)
        ]
        await asyncio.gather(*(handle.collect() for handle in handles))
        stats = engine.stats()
    finally:
        await engine.stop()
    return {
        "max_batch_size": max_batch_size,
        "requests": requests,
        "completed": stats["requests_completed"],
        "tokens_per_second": stats["tokens_per_second"],
        "ttft_p50_ms": stats["ttft_p50_ms"],
        "ttft_p95_ms": stats["ttft_p95_ms"],
        "tpot_p95_ms": stats["tpot_p95_ms"],
        "avg_batch_size": stats["avg_batch_size"],
        "prefix_hits": stats["kv"]["prefix_hits"],
    }


def main() -> int:
    report = {
        "batch_1": asyncio.run(run_scenario(1)),
        "batch_16": asyncio.run(run_scenario(16)),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

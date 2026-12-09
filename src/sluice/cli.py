"""CLI for Sluice."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import List, Optional

from sluice.api import create_app, default_engine


async def _demo(requests: int, max_batch_size: int) -> dict:
    engine = default_engine(max_batch_size=max_batch_size, step_latency_s=0.001)
    await engine.start()
    handles = [
        engine.submit(f"demo request {index % 4} with shared context", max_tokens=16)
        for index in range(requests)
    ]
    texts = []
    for handle in handles:
        events = await handle.collect()
        texts.append("".join(event.token for event in events if event.token))
    stats = engine.stats()
    await engine.stop()
    return {"sample": texts[:2], "stats": stats}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="sluice")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the OpenAI-compatible API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8002)
    serve.add_argument("--max-batch-size", type=int, default=8)
    serve.add_argument("--max-batch-tokens", type=int, default=512)
    serve.add_argument("--num-blocks", type=int, default=1024)

    demo = sub.add_parser("demo", help="Run a local batching demo")
    demo.add_argument("--requests", type=int, default=16)
    demo.add_argument("--max-batch-size", type=int, default=8)

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        engine = default_engine(
            max_batch_size=args.max_batch_size,
            max_batch_tokens=args.max_batch_tokens,
            num_blocks=args.num_blocks,
        )
        uvicorn.run(create_app(engine), host=args.host, port=args.port)
        return 0
    if args.command == "demo":
        report = asyncio.run(_demo(args.requests, args.max_batch_size))
        print(json.dumps(report, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

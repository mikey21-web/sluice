# Sluice

Contributor: Udaya Kiran Tumma.

An OpenAI-compatible LLM serving engine focused on the systems layer:
**continuous batching, paged KV cache, prefix caching, SSE streaming,
backpressure, cancellation, and serving metrics.**

## What is implemented

- OpenAI-style `/v1/completions` and `/v1/chat/completions` (streaming and JSON)
- Continuous batching with decode-first scheduling and chunked prefill
- Paged KV cache with full-prefix block sharing and LRU-style eviction
- Per-request cancellation and bounded queue backpressure
- Prometheus `/metrics`, `/stats`, `/health`, `/v1/models`
- Deterministic mock backend, so the whole stack runs on CPU
- Benchmark comparing `max_batch=1` vs `max_batch=16`

## Architecture

```text
OpenAI-compatible API
        |
        v
  admission / backpressure
        |
        v
  continuous-batching scheduler  <---->  paged KV cache
        |                                  |  block allocator
        v                                  |  prefix cache
  mock model backend                       |  LRU eviction
        |
        v
  token streams -> SSE / JSON
        |
        v
  metrics: TTFT, TPOT, queue time, throughput, cache hit
```

## Quick start

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv/Scripts/python.exe -m pytest
```

Run the API:

```bash
.venv/Scripts/python.exe -m sluice.cli serve --port 8002
```

```bash
curl -X POST http://127.0.0.1:8002/v1/completions \
  -H "content-type: application/json" \
  -d '{"model":"mock","prompt":"hello world","max_tokens":8}'
```

Streaming:

```bash
curl -N -X POST http://127.0.0.1:8002/v1/completions \
  -H "content-type: application/json" \
  -d '{"model":"mock","prompt":"hello world","max_tokens":8,"stream":true}'
```

Local demo:

```bash
.venv/Scripts/python.exe -m sluice.cli demo --requests 32 --max-batch-size 16
```

## Benchmark

```bash
.venv/Scripts/python.exe benchmarks/bench.py
```

120 requests, 24 output tokens each, deterministic mock backend, shared prompt
prefix. Measured on this machine:

```text
max_batch=1    67 tok/s    TTFT p95 40.3 s    avg batch 1.0
max_batch=16  961 tok/s    TTFT p95  2.66 s   avg batch 15.0
```

~14× throughput and ~15× lower TTFT p95 from continuous batching. These are
mock-backend numbers: they measure scheduling efficiency, not GPU speed.

## Design notes

- **KV cache:** prompt blocks are hashed cumulatively; identical prefixes share
  blocks by reference count. Freed blocks stay available as a prefix cache
  until another request needs them.
- **Scheduler:** decodes are planned before prefills to protect TPOT; prefill is
  chunked and capped so one long prompt cannot monopolize a step.
- **Engine:** one asyncio loop owns scheduling and token emission. Each request
  gets a bounded event queue consumed by the API stream.
- **Backpressure:** `waiting + running >= max_queue` returns HTTP 429 with
  `Retry-After`.
- **Cancellation:** removes the request from the scheduler and frees its KV
  blocks; the stream receives a terminal `cancelled` event.

## Limits

- Mock backend only; no GPU kernels or real model weights.
- KV blocks are simulated metadata, not tensors.
- Single-process asyncio engine; no distributed frontend/history/matching split.
- Prefix sharing is exact-prefix, block-aligned.

## License

MIT.

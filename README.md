# Sluice

Contributor: Udaya Kiran Tumma.

An OpenAI-compatible LLM serving engine focused on the systems layer:
**continuous batching, paged KV cache, prefix caching, SSE streaming,
backpressure, cancellation, and serving metrics.**

Status: building.

## Problem

Naive LLM servers process one request at a time or batch statically. That wastes
GPU time, inflates time-to-first-token (TTFT), and lets long generations block
short ones. Sluice implements the scheduling and memory-management pieces that
make serving efficient.

## Planned architecture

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
  model backend (mock / provider)          |  LRU eviction
        |
        v
  token streams -> SSE / JSON
        |
        v
  metrics: TTFT, TPOT, queue time, throughput, cache hit
```

## Goals

- OpenAI-compatible `/v1/completions` and `/v1/chat/completions`.
- Streaming and non-streaming responses.
- Continuous batching with token budgets and fairness.
- Paged KV cache with prefix sharing and eviction.
- Request cancellation and bounded queue backpressure.
- Prometheus metrics and a load-test benchmark.
- Deterministic mock backend, so tests run without a GPU.

## Non-goals

- Training or fine-tuning.
- Reproducing a specific commercial inference stack.
- GPU kernels.

## License

MIT.

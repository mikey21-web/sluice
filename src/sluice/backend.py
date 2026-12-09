"""Model backend interface and deterministic mock backend."""

from __future__ import annotations

import asyncio
import hashlib
from typing import List, Optional

from sluice.models import GenerationRequest

DEFAULT_VOCAB = [
    "the",
    "system",
    "returns",
    "a",
    "grounded",
    "answer",
    "with",
    "citations",
    "and",
    "bounded",
    "latency",
    "for",
    "every",
    "request",
]


class MockBackend:
    """Deterministic token generator with configurable batch latency.

    Decode latency is mostly per-step, not per-request, so larger batches
    amortize work like a real accelerator.
    """

    def __init__(
        self,
        *,
        vocab: Optional[List[str]] = None,
        base_latency_s: float = 0.0005,
        prefill_per_token_s: float = 0.00001,
        decode_step_s: float = 0.002,
        per_decode_request_s: float = 0.00002,
    ) -> None:
        self.vocab = vocab or DEFAULT_VOCAB
        self.base_latency_s = base_latency_s
        self.prefill_per_token_s = prefill_per_token_s
        self.decode_step_s = decode_step_s
        self.per_decode_request_s = per_decode_request_s

    async def step(self, *, batch_size: int, prefill_tokens: int, decode_tokens: int) -> None:
        delay = self.base_latency_s + prefill_tokens * self.prefill_per_token_s
        if decode_tokens:
            delay += self.decode_step_s + decode_tokens * self.per_decode_request_s
        if batch_size > 0:
            delay += 0.000001 * batch_size
        if delay > 0:
            await asyncio.sleep(delay)

    def token(self, request: GenerationRequest) -> str:
        digest = hashlib.blake2b(
            f"{request.id}:{len(request.generated)}".encode("utf-8"), digest_size=4
        ).digest()
        return self.vocab[int.from_bytes(digest, "big") % len(self.vocab)]

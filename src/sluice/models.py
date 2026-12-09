"""Core request and event models."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GenerationRequest:
    prompt: str
    max_tokens: int = 64
    priority: int = 0
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    prompt_tokens: List[str] = field(default_factory=list)
    generated: List[str] = field(default_factory=list)
    status: str = "waiting"  # waiting | running | finished | cancelled | failed
    arrival: float = field(default_factory=time.monotonic)
    started_at: Optional[float] = None
    first_token_at: Optional[float] = None
    finished_at: Optional[float] = None
    prefill_remaining: int = 0
    prefilled: bool = False
    kv_blocks: List[int] = field(default_factory=list)
    cached_tokens: int = 0
    finish_reason: Optional[str] = None
    error: Optional[str] = None

    def prompt_token_count(self) -> int:
        return len(self.prompt_tokens)

    def total_token_capacity(self) -> int:
        return len(self.prompt_tokens) + self.max_tokens


@dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token: str
    index: int
    finish_reason: Optional[str] = None

"""Sluice: OpenAI-compatible LLM serving engine."""

from sluice.backend import MockBackend
from sluice.engine import BackpressureError, Engine, Handle
from sluice.kv_cache import Allocation, OutOfKVError, PagedKVCache
from sluice.metrics import Metrics, percentile
from sluice.models import GenerationRequest, TokenEvent
from sluice.scheduler import BatchEntry, ContinuousBatchScheduler

__all__ = [
    "Allocation",
    "BackpressureError",
    "BatchEntry",
    "ContinuousBatchScheduler",
    "Engine",
    "GenerationRequest",
    "Handle",
    "Metrics",
    "MockBackend",
    "OutOfKVError",
    "PagedKVCache",
    "TokenEvent",
    "percentile",
]

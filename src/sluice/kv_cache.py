"""Paged KV cache with prefix sharing and LRU-style eviction."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple


class OutOfKVError(Exception):
    """Raised when the KV cache cannot satisfy an allocation."""


@dataclass
class Block:
    id: int
    ref_count: int = 0
    prefix: Optional[str] = None
    last_used: float = 0.0


@dataclass(frozen=True)
class Allocation:
    blocks: Tuple[int, ...]
    cached_tokens: int


class PagedKVCache:
    """A block allocator that shares full prompt-prefix blocks between requests."""

    def __init__(self, num_blocks: int = 1024, block_size: int = 16) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block(id=index) for index in range(num_blocks)]
        self._free: List[int] = list(range(num_blocks))
        self._free_set = set(self._free)
        self.prefix_map: Dict[str, int] = {}
        self.request_blocks: Dict[str, Tuple[int, ...]] = {}
        self.prefix_hits = 0
        self.prefix_misses = 0
        self.evictions = 0

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def _prefix_hashes(self, tokens: List[str]) -> Iterator[str]:
        hasher = hashlib.blake2b(digest_size=8)
        for index, token in enumerate(tokens):
            hasher.update(token.encode("utf-8"))
            hasher.update(b"\x00")
            if (index + 1) % self.block_size == 0:
                yield hasher.copy().hexdigest()

    def _take_block(self) -> Optional[int]:
        if not self._free:
            return None
        block_id = self._free.pop()
        self._free_set.discard(block_id)
        block = self.blocks[block_id]
        if block.prefix is not None:
            if self.prefix_map.get(block.prefix) == block_id:
                del self.prefix_map[block.prefix]
            self.evictions += 1
            block.prefix = None
        return block_id

    def _release(self, block_ids: List[int]) -> None:
        for block_id in block_ids:
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count <= 0:
                block.ref_count = 0
                if block_id not in self._free_set:
                    self._free.append(block_id)
                    self._free_set.add(block_id)

    def allocate(self, request_id: str, prompt_tokens: List[str], total_tokens: int) -> Allocation:
        if request_id in self.request_blocks:
            raise ValueError(f"request already allocated: {request_id}")
        allocated: List[int] = []
        cached_tokens = 0
        try:
            for prefix_hash in self._prefix_hashes(prompt_tokens):
                block_id = self.prefix_map.get(prefix_hash)
                if block_id is not None:
                    if block_id in self._free_set:
                        self._free.remove(block_id)
                        self._free_set.discard(block_id)
                    block = self.blocks[block_id]
                    block.ref_count += 1
                    block.last_used = time.monotonic()
                    allocated.append(block_id)
                    cached_tokens += self.block_size
                    self.prefix_hits += 1
                else:
                    block_id = self._take_block()
                    if block_id is None:
                        raise OutOfKVError("KV cache exhausted during prefix allocation")
                    block = self.blocks[block_id]
                    block.ref_count = 1
                    block.prefix = prefix_hash
                    block.last_used = time.monotonic()
                    self.prefix_map[prefix_hash] = block_id
                    allocated.append(block_id)
                    self.prefix_misses += 1

            needed = max(0, math.ceil(total_tokens / self.block_size) - len(allocated))
            for _ in range(needed):
                block_id = self._take_block()
                if block_id is None:
                    raise OutOfKVError("KV cache exhausted")
                block = self.blocks[block_id]
                block.ref_count = 1
                block.last_used = time.monotonic()
                allocated.append(block_id)
        except OutOfKVError:
            self._release(allocated)
            raise

        self.request_blocks[request_id] = tuple(allocated)
        return Allocation(blocks=tuple(allocated), cached_tokens=cached_tokens)

    def free(self, request_id: str) -> int:
        blocks = self.request_blocks.pop(request_id, ())
        self._release(list(blocks))
        return len(blocks)

    def stats(self) -> Dict[str, int]:
        return {
            "blocks": self.num_blocks,
            "block_size": self.block_size,
            "used_blocks": self.used_blocks,
            "free_blocks": self.free_blocks,
            "prefix_hits": self.prefix_hits,
            "prefix_misses": self.prefix_misses,
            "evictions": self.evictions,
            "cached_prefixes": len(self.prefix_map),
        }

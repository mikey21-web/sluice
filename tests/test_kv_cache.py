import pytest

from sluice.kv_cache import OutOfKVError, PagedKVCache


def test_prefix_blocks_are_shared() -> None:
    cache = PagedKVCache(num_blocks=8, block_size=2)
    first = cache.allocate("r1", list("abcdefgh"), 8)
    assert first.cached_tokens == 0
    cache.free("r1")

    second = cache.allocate("r2", list("abcdefgh"), 8)
    assert second.cached_tokens == 8
    assert cache.prefix_hits == 4


def test_out_of_kv_raises_and_releases_partial_allocation() -> None:
    cache = PagedKVCache(num_blocks=2, block_size=2)
    cache.allocate("r1", list("abcd"), 4)
    with pytest.raises(OutOfKVError):
        cache.allocate("r2", list("wxyz"), 4)
    assert cache.used_blocks == 2
    cache.free("r1")
    assert cache.free_blocks == 2


def test_free_block_with_prefix_is_evicted_when_reused() -> None:
    cache = PagedKVCache(num_blocks=1, block_size=2)
    cache.allocate("r1", list("ab"), 2)
    cache.free("r1")
    cache.allocate("r2", list("xy"), 2)
    assert cache.evictions == 1
    assert cache.stats()["cached_prefixes"] == 1

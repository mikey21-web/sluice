from sluice.metrics import percentile


def test_percentile_edges() -> None:
    assert percentile([], 0.95) == 0.0
    assert percentile([10], 0.95) == 10
    assert percentile([1, 2, 3, 4, 5], 0.95) == 5
    assert percentile([5, 1, 3, 2, 4], 0.50) == 3

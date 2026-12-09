from sluice.kv_cache import PagedKVCache
from sluice.models import GenerationRequest
from sluice.scheduler import ContinuousBatchScheduler


def _request(rid: str, prompt: str, max_tokens: int = 4, priority: int = 0) -> GenerationRequest:
    return GenerationRequest(
        prompt=prompt,
        max_tokens=max_tokens,
        priority=priority,
        id=rid,
        prompt_tokens=prompt.split(),
    )


def test_prefill_then_decode_until_finished() -> None:
    scheduler = ContinuousBatchScheduler(
        PagedKVCache(num_blocks=32, block_size=4),
        max_batch_size=2,
        max_batch_tokens=20,
        max_prefill_per_step=4,
    )
    request = _request("r1", "a b c d", max_tokens=4)
    scheduler.enqueue(request)
    assert len(scheduler.admit(0.0)) == 1

    for _ in range(12):
        plan = scheduler.plan()
        if not plan:
            break
        scheduler.complete(plan, lambda _: "tok")
    assert request.status == "finished"
    assert len(request.generated) == 4
    assert scheduler.running_count == 0


def test_plan_respects_token_budget_and_prefills_in_chunks() -> None:
    scheduler = ContinuousBatchScheduler(
        PagedKVCache(num_blocks=32, block_size=4),
        max_batch_size=2,
        max_batch_tokens=5,
        max_prefill_per_step=4,
    )
    scheduler.enqueue(_request("r1", "a b c d e f g h", max_tokens=2))
    scheduler.admit(0.0)
    plan = scheduler.plan()
    assert sum(entry.tokens for entry in plan) <= 5
    assert all(entry.phase == "prefill" for entry in plan)


def test_cancel_waiting_and_running() -> None:
    scheduler = ContinuousBatchScheduler(PagedKVCache(num_blocks=8, block_size=4))
    waiting = _request("waiting", "a b")
    scheduler.enqueue(waiting)
    assert scheduler.cancel("waiting") is waiting
    assert scheduler.waiting_count == 0

    running = _request("running", "a b")
    scheduler.enqueue(running)
    scheduler.admit(0.0)
    assert scheduler.cancel("running") is running
    assert scheduler.running_count == 0

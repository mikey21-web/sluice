"""OpenAI-compatible HTTP API."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from sluice.backend import MockBackend
from sluice.engine import BackpressureError, Engine, Handle
from sluice.kv_cache import PagedKVCache
from sluice.metrics import Metrics
from sluice.scheduler import ContinuousBatchScheduler


def default_engine(
    *,
    max_batch_size: int = 8,
    max_batch_tokens: int = 512,
    num_blocks: int = 1024,
    block_size: int = 16,
    step_latency_s: float = 0.001,
    max_queue: int = 128,
) -> Engine:
    kv_cache = PagedKVCache(num_blocks=num_blocks, block_size=block_size)
    scheduler = ContinuousBatchScheduler(
        kv_cache,
        max_batch_size=max_batch_size,
        max_batch_tokens=max_batch_tokens,
    )
    backend = MockBackend(
        base_latency_s=step_latency_s / 2,
        prefill_per_token_s=0.0,
        decode_step_s=step_latency_s,
        per_decode_request_s=0.00001,
    )
    return Engine(scheduler, backend, Metrics(), max_queue=max_queue)


class CompletionRequest(BaseModel):
    model: str = "mock"
    prompt: str | List[str]
    max_tokens: int = Field(default=64, ge=1, le=4096)
    stream: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "mock"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=4096)
    stream: bool = False


def _prompt_of(request: CompletionRequest) -> str:
    return request.prompt if isinstance(request.prompt, str) else "\n".join(request.prompt)


def _chat_prompt(messages: List[ChatMessage]) -> str:
    return "\n".join(f"{message.role}: {message.content}" for message in messages)


async def _collect(handle: Handle) -> tuple[str, str]:
    events = await handle.collect()
    text = "".join(event.token for event in events if event.token)
    finish = next((event.finish_reason for event in reversed(events) if event.finish_reason), "stop")
    return text, finish


def _sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


async def _completion_stream(engine: Engine, handle: Handle, model: str) -> AsyncIterator[str]:
    completion_id = f"cmpl-{uuid.uuid4().hex}"
    try:
        async for event in handle:
            choice = {
                "index": 0,
                "text": event.token,
                "finish_reason": event.finish_reason,
            }
            yield _sse(
                {
                    "id": completion_id,
                    "object": "text_completion",
                    "model": model,
                    "choices": [choice],
                }
            )
            if event.finish_reason:
                break
        yield "data: [DONE]\n\n"
    finally:
        if handle.request.status not in {"finished", "cancelled"}:
            engine.cancel(handle.request.id)


async def _chat_stream(engine: Engine, handle: Handle, model: str) -> AsyncIterator[str]:
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    try:
        async for event in handle:
            choice = {
                "index": 0,
                "delta": {"content": event.token} if event.token else {},
                "finish_reason": event.finish_reason,
            }
            yield _sse(
                {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [choice],
                }
            )
            if event.finish_reason:
                break
        yield "data: [DONE]\n\n"
    finally:
        if handle.request.status not in {"finished", "cancelled"}:
            engine.cancel(handle.request.id)


def create_app(engine: Optional[Engine] = None) -> FastAPI:
    serving = engine or default_engine()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await serving.start()
        try:
            yield
        finally:
            await serving.stop()

    app = FastAPI(title="Sluice", version="0.1.0", lifespan=lifespan)
    app.state.engine = serving

    @app.get("/health")
    def health() -> dict[str, Any]:
        stats = serving.stats()
        return {"status": "ok", "waiting": stats["waiting"], "running": stats["running"]}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return serving.stats()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return serving.metrics.prometheus()

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "mock", "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest) -> Any:
        prompt = _prompt_of(request)
        try:
            handle = serving.submit(prompt, request.max_tokens)
        except BackpressureError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "1"}) from exc
        if request.stream:
            return StreamingResponse(
                _completion_stream(serving, handle, request.model),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        text, finish = await _collect(handle)
        return {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "model": request.model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": len(handle.request.prompt_tokens),
                "completion_tokens": len(handle.request.generated),
                "total_tokens": len(handle.request.prompt_tokens) + len(handle.request.generated),
            },
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Any:
        prompt = _chat_prompt(request.messages)
        try:
            handle = serving.submit(prompt, request.max_tokens)
        except BackpressureError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "1"}) from exc
        if request.stream:
            return StreamingResponse(
                _chat_stream(serving, handle, request.model),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        text, finish = await _collect(handle)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }
            ],
            "usage": {
                "prompt_tokens": len(handle.request.prompt_tokens),
                "completion_tokens": len(handle.request.generated),
                "total_tokens": len(handle.request.prompt_tokens) + len(handle.request.generated),
            },
        }

    return app


app = create_app()

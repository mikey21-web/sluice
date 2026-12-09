from fastapi.testclient import TestClient

from sluice.api import create_app, default_engine


def _client() -> TestClient:
    return TestClient(create_app(default_engine(step_latency_s=0.0, max_batch_size=4)))


def test_completion_and_chat_endpoints() -> None:
    with _client() as client:
        completion = client.post(
            "/v1/completions",
            json={"model": "mock", "prompt": "hello world", "max_tokens": 4},
        )
        assert completion.status_code == 200
        body = completion.json()
        assert body["object"] == "text_completion"
        assert body["choices"][0]["text"]

        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 3,
            },
        )
        assert chat.status_code == 200
        assert chat.json()["choices"][0]["message"]["role"] == "assistant"


def test_streaming_completion() -> None:
    with _client() as client:
        with client.stream(
            "POST",
            "/v1/completions",
            json={"model": "mock", "prompt": "stream me", "max_tokens": 3, "stream": True},
        ) as response:
            text = "".join(response.iter_text())
    assert response.status_code == 200
    assert "text_completion" in text
    assert "[DONE]" in text


def test_health_metrics_and_stats() -> None:
    with _client() as client:
        assert client.get("/health").json()["status"] == "ok"
        metrics = client.get("/metrics").text
        assert "sluice_requests_submitted_total" in metrics
        stats = client.get("/stats").json()
        assert "kv" in stats
        assert client.get("/v1/models").json()["data"][0]["id"] == "mock"

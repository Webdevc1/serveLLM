"""Checks the API speaks OpenAI's format, streaming and not (uses GPT-2: small and fast)."""
import json

import pytest
from fastapi.testclient import TestClient

from servellm.server import create_app

REQUEST = {"messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 8, "temperature": 0}


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app("weights/gpt2"))


def test_health_and_models(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["id"] == "gpt2"


def test_chat_completion(client):
    body = client.post("/v1/chat/completions", json=REQUEST).json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert 1 <= body["usage"]["completion_tokens"] <= 8


def test_streaming_gives_same_text(client):
    full = client.post("/v1/chat/completions", json=REQUEST).json()["choices"][0]["message"]["content"]
    raw = client.post("/v1/chat/completions", json={**REQUEST, "stream": True}).text
    events = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert streamed == full
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")


def test_rejects_request_without_messages(client):
    assert client.post("/v1/chat/completions", json={"max_tokens": 5}).status_code == 422

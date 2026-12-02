import json
from types import SimpleNamespace

import pytest

from eval_miner import gateway, judge
from eval_miner.config import Settings


class FakeSpace:
    def __init__(self, payload=None, event="complete"):
        self.payload, self.event, self.calls = payload, event, []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json, headers))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"event_id": "e1"})

    def get(self, url, headers=None, timeout=None):
        data = "null" if self.event == "error" else json_dumps([self.payload])
        return SimpleNamespace(raise_for_status=lambda: None, text=f"event: {self.event}\ndata: {data}\n\n")


def json_dumps(obj):
    return json.dumps(obj)


@pytest.fixture
def space(monkeypatch):
    def install(payload=None, event="complete"):
        fake = FakeSpace(payload, event)
        monkeypatch.setattr(gateway.httpx, "post", fake.post)
        monkeypatch.setattr(gateway.httpx, "get", fake.get)
        return fake

    return install


def settings(**kw):
    return Settings(
        data_dir=".",
        ollama_url="",
        judge_model="",
        embed_model="",
        timeout_s=5,
        gateway_space="oshom/self-healing-llm-gateway",
        hf_token="hf_test",
        **kw,
    )


def test_space_url():
    assert gateway.space_url("oshom/self-healing-llm-gateway") == "https://oshom-self-healing-llm-gateway.hf.space"
    assert gateway.space_url("https://x.test/") == "https://x.test"


def test_chat_returns_real_answer_and_sends_token(space):
    fake = space({"content": "42", "served_model": "Qwen/Qwen2.5-1.5B-Instruct", "mock": False})
    out = gateway.chat([{"role": "user", "content": "17 + 25?"}], "oshom/self-healing-llm-gateway", "hf_test")
    assert out["content"] == "42"
    url, body, headers = fake.calls[0]
    assert url.endswith("/gradio_api/call/chat") and body["data"][1:] == ["balanced", 256]
    assert headers == {"Authorization": "Bearer hf_test"}


@pytest.mark.parametrize(
    "payload,event,match",
    [
        ({"content": "[mock] ok", "mock": True}, "complete", "free GPU quota"),
        ({"error": "429 rate_limited"}, "complete", "refused"),
        (None, "error", "returned an error"),
        ({"content": "  ", "mock": False}, "complete", "empty"),
    ],
)
def test_chat_failures_are_unavailable(space, payload, event, match):
    space(payload, event)
    with pytest.raises(gateway.GatewayUnavailable, match=match):
        gateway.chat([{"role": "user", "content": "hi"}], "o/s")


def test_live_vote_parses_model_verdict(space):
    space({"content": '{"score": 5, "reason": "correct sum"}', "served_model": "microsoft/Phi-3.5-mini-instruct"})
    vote = judge.Judge(settings()).live_vote("What is 17 + 25?", "42")
    assert vote["score"] == 5 and vote["pass"] and vote["judge"].startswith("gateway:microsoft/Phi-3.5")


def test_live_vote_falls_back_when_gateway_unavailable(space):
    space({"content": "[mock]", "mock": True})
    j = judge.Judge(settings())
    assert j.live_vote("q", "a") is None and j.fallbacks == 1


def test_live_vote_off_without_space():
    assert judge.Judge(None).live_vote("q", "a") is None

import json

import numpy as np
import pytest

from eval_miner import cluster, embed, ingest, judge, redact, sample
from eval_miner.config import Settings
from eval_miner.io import read_jsonl, write_jsonl


# ---------------------------------------------------------------- redact

@pytest.mark.parametrize("text,kind", [
    ("mail bob.smith+x@corp.example.com now", "EMAIL"),
    ("call (555) 123-4567 today", "PHONE"),
    ("call +1 555.123.4567 today", "PHONE"),
    ("key sk-abcdefghijklmnop1234 leaked", "KEY"),
    ("aws AKIAABCDEFGHIJKLMNOP here", "KEY"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz", "KEY"),
    ("card 4111 1111 1111 1111 charged", "CARD"),
    ("card 4111-1111-1111-1111 charged", "CARD"),
    ("from 192.168.10.254 again", "IP"),
])
def test_redact_kinds(text, kind):
    out, hits = redact.redact(text)
    assert f"[{kind}]" in out and hits.get(kind) == 1


def test_redact_leaves_non_luhn_digit_runs():
    assert not redact.luhn("1234567890123456")
    out, hits = redact.redact("order 1234567890123456 shipped")  # 16 digits, fails Luhn
    assert hits == {} and "1234567890123456" in out


def test_redact_empty_and_clean():
    assert redact.redact("") == ("", {})
    assert redact.redact(None) == ("", {})
    assert redact.redact("What is 2 + 2?") == ("What is 2 + 2?", {})


# ---------------------------------------------------------------- io + ingest

def _line(**kw):
    base = {"msg": "request served", "request_id": "r1", "prompt": "hi", "response": "hello",
            "provider": "mock", "tier": "fast", "latency_ms": 12.5}
    return {**base, **kw}


def test_read_jsonl_skips_garbage(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a":1}\n\nnot json\n[1,2]\n{"b":2}\n', encoding="utf-8")
    assert list(read_jsonl(p)) == [{"a": 1}, {"b": 2}]
    assert list(read_jsonl(tmp_path / "missing.jsonl")) == []


def test_ingest_filters_dedupes_redacts(tmp_path):
    p = tmp_path / "logs.jsonl"
    write_jsonl(p, [
        _line(prompt="email me at a@b.co"),
        _line(),  # duplicate request_id
        {"msg": "circuit closed", "provider": "x"},
        {"msg": "request served", "request_id": "r9"},  # no prompt
        _line(request_id="r2", prompt=None, messages=[{"role": "system", "content": "s"},
                                                      {"role": "user", "content": "from messages"}]),
    ])
    recs, stats = ingest.ingest([p])
    assert [r["id"] for r in recs] == ["r1", "r2"]
    assert recs[0]["prompt"] == "email me at [EMAIL]" and recs[0]["pii_redacted"] == {"EMAIL": 1}
    assert recs[0]["model"] == "fast"
    assert recs[1]["prompt"] == "from messages"
    assert stats == {"lines": 5, "records": 2, "skipped": 2, "duplicates": 1, "pii": {"EMAIL": 1}}


def test_ingest_id_fallback_is_content_hash():
    a = ingest.normalize(_line(request_id=None))
    b = ingest.normalize(_line(request_id=None, response="other"))
    assert a["id"] != b["id"] and len(a["id"]) == 12


# ---------------------------------------------------------------- embed + cluster

def test_hashed_embeddings_similarity():
    x, backend = embed.embed(["What is 3 + 4?", "What is 91 + 12?", "Translate 'hello' to French."])
    assert backend == "hashed-tfidf"
    assert np.allclose(np.linalg.norm(x, axis=1), 1)
    assert x[0] @ x[1] > 0.9 > x[0] @ x[2]


def test_embed_falls_back_when_ollama_down():
    s = Settings(data_dir=None, ollama_url="http://127.0.0.1:9", judge_model="", embed_model="nope", timeout_s=1)
    _, backend = embed.embed(["a b c"], s)
    assert backend == "hashed-tfidf"


def _blobs(seed=1):
    rng = np.random.default_rng(seed)
    centers = np.eye(8)[:4] * 5
    return np.vstack([c + rng.normal(0, 0.2, (30, 8)) for c in centers])


def test_choose_k_recovers_blobs_deterministically():
    x = _blobs()
    k, labels, cents, scores = cluster.choose_k(x, k_max=8)
    assert k == 4 and len(set(labels[:30])) == 1 and len(set(labels)) == 4
    k2, labels2, *_ = cluster.choose_k(x, k_max=8)
    assert k2 == k and (labels2 == labels).all()


def test_choose_k_tiny_input():
    k, labels, _, _ = cluster.choose_k(np.ones((2, 3)))
    assert k == 1 and list(labels) == [0, 0]


# ---------------------------------------------------------------- sample

def test_select_representatives_and_edges():
    recs = [{"id": str(i), "prompt": "p", "response": "fine answer", "status": "ok", "latency_ms": 100.0}
            for i in range(40)]
    recs[5]["status"], recs[5]["response"] = "error", ""
    recs[6]["response"] = "I'm sorry, I cannot help with that."
    recs[7]["latency_ms"] = 99999.0
    x = np.vstack([np.ones((20, 2)), -np.ones((20, 2))]) + np.arange(40)[:, None] * 1e-3
    labels = np.array([0] * 20 + [1] * 20)
    cents = np.array([x[:20].mean(0), x[20:].mean(0)])
    sel = {r["id"]: r["reason"] for r in sample.select(recs, x, labels, cents)}
    assert sel["5"] == "edge:error" and sel["6"] == "edge:refusal" and sel["7"] == "edge:latency"
    assert list(sel.values()).count("representative") == 2
    assert sample.coverage([{"cluster": 0}], 2) == {"clusters": 2, "covered": 1, "ratio": 0.5}


# ---------------------------------------------------------------- judge

@pytest.mark.parametrize("prompt,resp,score", [
    ("What is 2 + 3?", "2 + 3 = 5.", 5),
    ("What is 2 + 3?", "2 + 3 = 6.", 1),
    ("Anything", "", 1),
    ("Anything", "I'm sorry, I cannot help with that request.", 2),
    ("Write a Python function to add.", "```python\ndef add(a, b):\n    return a + b\n```", 4),
    ("Write a Python function to add.", "```python\ndef f(x):\n    return x\n```", 2),
    ("Write a Python function to add.", "Just add them.", 2),
    ("Summarize this.", "A complete and helpful summary.", 4),
])
def test_heuristic_judge(prompt, resp, score):
    out = judge.heuristic(prompt, resp)
    assert out["score"] == score and out["pass"] == (score >= 3) and out["judge"] == "heuristic-v1"


def test_judge_caches():
    cache = {}
    j = judge.Judge(cache=cache)
    a = j("What is 1 + 1?", "2")
    assert len(cache) == 1 and j("What is 1 + 1?", "2") is a


def test_ollama_judge_parses_and_clamps(monkeypatch):
    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": 'noise {"score": 9, "pass": true, "reason": "ok"}'}}

    seen = {}
    monkeypatch.setattr(judge.httpx, "post", lambda url, json, timeout: seen.update(json) or R())
    s = Settings(data_dir=None, ollama_url="http://x", judge_model="m", embed_model="", timeout_s=1)
    out = judge.Judge(s)("p", "r")
    assert out == {"score": 5, "pass": True, "reason": "ok", "judge": "ollama:m-v1"}
    assert seen["format"] == "json" and seen["options"]["temperature"] == 0


def test_ollama_judge_falls_back_uncached():
    s = Settings(data_dir=None, ollama_url="http://127.0.0.1:9", judge_model="m", embed_model="", timeout_s=1)
    j = judge.Judge(s)
    out = j("What is 2 + 2?", "4")
    assert out["judge"] == "heuristic-v1" and j.fallbacks == 1 and j.cache == {}


def test_synth_is_deterministic():
    from eval_miner import synth
    assert json.dumps(synth.generate(20, 3)) == json.dumps(synth.generate(20, 3))


def test_ingest_real_gateway_line_shape():
    """Exact shape self-healing-llm-gateway emits with GATEWAY_LOG_PAYLOADS=true."""
    line = {"ts": "2026-11-29T09:24:56.559720+00:00", "level": "INFO", "logger": "app.gateway",
            "msg": "request served", "trace_id": "0f" * 16, "request_id": "851bdae4", "team": "alpha",
            "tier": "balanced", "provider": "primary", "attempts": ["secondary: circuit open"],
            "latency_ms": 2.81, "stream": True,
            "messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": "Email jane.doe@corp.com about it"}],
            "response": "Sent to jane.doe@corp.com."}
    rec = ingest.normalize(line)
    assert rec["prompt"] == "Email [EMAIL] about it" and rec["response"] == "Sent to [EMAIL]."
    assert rec["model"] == "balanced" and rec["status"] == "ok" and rec["pii_redacted"] == {"EMAIL": 2}

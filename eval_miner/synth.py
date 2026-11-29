"""Synthetic gateway logs (same shape as self-healing-llm-gateway JsonFormatter + prompt/response)."""
import random
import uuid
from datetime import datetime, timedelta, timezone

from .io import write_jsonl

TEAMS = ["search", "support", "billing", "growth"]
TIERS = {"fast": "llama3-8b", "balanced": "qwen2.5-7b", "premium": "gpt-4o"}
PROVIDERS = ["ollama", "groq", "openai", "mock"]
NAMES = ["alice", "bob", "carol", "dave", "erin"]


def _math(r):
    a, b = r.randint(2, 99), r.randint(2, 99)
    right = r.random() > 0.15
    ans = a + b if right else a + b + r.choice([-3, -1, 1, 10])
    return f"What is {a} + {b}?", f"{a} + {b} = {ans}."


def _summarize(r):
    topic = r.choice(["quarterly revenue", "the outage postmortem", "the onboarding doc", "a customer complaint"])
    return (f"Summarize {topic} in two sentences.",
            f"The {topic} covers key points and next steps. Owners were assigned and a follow-up is planned.")


def _code(r):
    fn = r.choice(["reverse a string", "check if a number is prime", "flatten a list", "parse a date"])
    return (f"Write a Python function to {fn}.",
            f"```python\ndef solve(x):\n    # {fn}\n    return x\n```\nThis function handles the {fn} case.")


def _support(r):
    name = r.choice(NAMES)
    email = f"{name}{r.randint(1, 99)}@example.com"
    phone = f"555-{r.randint(100, 999)}-{r.randint(1000, 9999)}"
    return (f"Customer {name} ({email}, {phone}) cannot log in. Draft a reply.",
            f"Hi {name}, sorry for the trouble. Please reset your password using the link we sent to {email}.")


def _translate(r):
    word = r.choice(["hello", "thank you", "good morning", "goodbye"])
    fr = {"hello": "bonjour", "thank you": "merci", "good morning": "bonjour", "goodbye": "au revoir"}[word]
    return f"Translate '{word}' to French.", f"'{word}' in French is '{fr}'."


def _secrets(r):
    key = "sk-" + "".join(r.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(24))
    ip = f"10.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}"
    return (f"My API key {key} fails from host {ip}. Card 4111 1111 1111 1111 was charged. Why?",
            "The key looks revoked. Rotate it in the dashboard and retry; the charge will be refunded.")


GENERATORS = [_math, _summarize, _code, _support, _translate, _secrets]


def generate(n=200, seed=7):
    r = random.Random(seed)
    t0 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        prompt, response = r.choice(GENERATORS)(r)
        tier = r.choice(list(TIERS))
        status, latency = "ok", round(r.lognormvariate(6.0, 0.5), 1)
        roll = r.random()
        if roll < 0.05:
            status, response = "error", ""
        elif roll < 0.10:
            response = "I'm sorry, I cannot help with that request."
        elif roll < 0.13:
            latency = round(latency * 20, 1)  # latency outlier
        rows.append({
            "ts": (t0 + timedelta(seconds=37 * i)).isoformat(),
            "level": "INFO",
            "logger": "gateway",
            "msg": "request served",
            "trace_id": uuid.UUID(int=r.getrandbits(128)).hex,
            "request_id": f"req-{i:05d}",
            "team": r.choice(TEAMS),
            "tier": tier,
            "model": TIERS[tier],
            "provider": r.choice(PROVIDERS),
            "attempts": 1 if r.random() > 0.1 else 2,
            "latency_ms": latency,
            "stream": False,
            "status": status,
            "prompt": prompt,
            "response": response,
        })
        if r.random() < 0.05:  # noise lines the ingester must skip
            rows.append({"ts": rows[-1]["ts"], "level": "INFO", "logger": "gateway", "msg": "circuit closed",
                         "provider": rows[-1]["provider"]})
    return rows


def write(path, n=200, seed=7):
    rows = generate(n, seed)
    write_jsonl(path, rows)
    return len(rows)

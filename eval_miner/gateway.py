"""Client for the self-healing LLM gateway's public Hugging Face Space.

The Space serves real open-source models (Qwen2.5, Phi-3.5, SmolLM2) on free ZeroGPU hardware and
exposes a Gradio `/chat` API: OpenAI-style messages in, the answer plus routing metadata out.
eval-miner uses it to answer live prompts and as a real LLM judge, with no paid API key.
"""
import json
import re

import httpx


class GatewayUnavailable(RuntimeError):
    """The gateway could not give a real model answer. The message is safe to show."""


def space_url(space):
    """`owner/name` -> `https://owner-name.hf.space`; full URLs pass through."""
    if space.startswith(("http://", "https://")):
        return space.rstrip("/")
    return "https://" + re.sub(r"[^a-z0-9-]", "-", space.lower().replace("/", "-")) + ".hf.space"


def _complete_event(body):
    event = None
    for line in body.splitlines():
        if line.startswith("event:"):
            event = line.partition(":")[2].strip()
        elif line.startswith("data:") and event == "error":
            raise GatewayUnavailable("the gateway Space returned an error")
        elif line.startswith("data:") and event == "complete":
            data = json.loads(line.partition(":")[2].strip())
            return data[0] if isinstance(data, list) and data else {}
    raise GatewayUnavailable("the gateway Space returned no result")


def chat(messages, space, token=None, tier="balanced", max_tokens=256, timeout_s=90.0):
    """One real model answer, or GatewayUnavailable. A mock answer counts as unavailable."""
    base = space_url(space)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        submit = httpx.post(f"{base}/gradio_api/call/chat", json={"data": [messages, tier, max_tokens]},
                            headers=headers, timeout=timeout_s)
        submit.raise_for_status()
        result = httpx.get(f"{base}/gradio_api/call/chat/{submit.json()['event_id']}", headers=headers,
                           timeout=timeout_s)
        result.raise_for_status()
        out = _complete_event(result.text)
    except GatewayUnavailable:
        raise
    except Exception as e:  # network, HTTP status, malformed response
        raise GatewayUnavailable(f"gateway call failed: {type(e).__name__}") from e
    if out.get("error"):
        raise GatewayUnavailable(f"gateway refused the request: {out['error']}")
    if out.get("mock"):
        raise GatewayUnavailable("every model was unavailable (usually the Space's free GPU quota)")
    if not (out.get("content") or "").strip():
        raise GatewayUnavailable("the model returned an empty answer")
    return out

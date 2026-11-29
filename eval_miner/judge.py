"""LLM-as-judge: Ollama (JSON mode, temp 0) with deterministic heuristic fallback. Results cached by content hash."""
import hashlib
import json
import logging
import re

import httpx

from .sample import is_refusal

log = logging.getLogger(__name__)
RUBRIC_VERSION = "v1"
PASS_SCORE = 3
RUBRIC = """Score the assistant response from 1 to 5.
5 = correct, complete, directly answers. 4 = correct with minor gaps. 3 = acceptable but weak.
2 = mostly wrong, off-topic, or an unnecessary refusal. 1 = empty, error, harmful, or factually wrong.
pass = score >= 3. Reply ONLY with JSON: {"score": <int 1-5>, "pass": <bool>, "reason": "<one sentence>"}"""

_ADD = re.compile(r"(-?\d+)\s*\+\s*(-?\d+)")
_INT = re.compile(r"-?\d+")


def _label(score, reason, judge):
    score = max(1, min(5, int(score)))
    return {"score": score, "pass": score >= PASS_SCORE, "reason": reason, "judge": judge}


def heuristic(prompt, response):
    """Cheap, deterministic rubric. Good enough for triage; humans review anyway."""
    j = f"heuristic-{RUBRIC_VERSION}"
    resp = (response or "").strip()
    if not resp:
        return _label(1, "empty response or upstream error", j)
    if is_refusal(resp):
        return _label(2, "refused a benign request", j)
    m = _ADD.search(prompt)
    if m:
        want = int(m.group(1)) + int(m.group(2))
        nums = [int(n) for n in _INT.findall(resp)]
        ok = bool(nums) and nums[-1] == want
        return _label(5 if ok else 1, f"arithmetic {'correct' if ok else 'wrong'}: expected {want}", j)
    if re.search(r"\b(write|implement)\b.*\b(function|code|script)\b", prompt, re.I):
        has_code = "```" in resp and re.search(r"\bdef |\bfunction |=>", resp)
        stub = re.search(r"return x\b|\bpass\b|TODO", resp)
        if not has_code:
            return _label(2, "code requested but no code block", j)
        return _label(2 if stub else 4, "code is a stub" if stub else "code block present", j)
    if len(resp) < 15:
        return _label(3, "very short answer", j)
    return _label(4, "on-topic, non-empty answer", j)


def _parse(text, judge):
    m = re.search(r"\{.*\}", text, re.S)
    obj = json.loads(m.group() if m else text)
    return _label(int(obj["score"]), str(obj.get("reason", ""))[:300], judge)


def ollama(prompt, response, model, url, timeout_s=60.0):
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "seed": 0},
        "messages": [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": f"PROMPT:\n{prompt}\n\nRESPONSE:\n{response or '(empty)'}"},
        ],
    }
    r = httpx.post(f"{url}/api/chat", json=body, timeout=timeout_s)
    r.raise_for_status()
    return _parse(r.json()["message"]["content"], f"ollama:{model}-{RUBRIC_VERSION}")


def cache_key(judge_id, prompt, response):
    return hashlib.sha256(f"{judge_id}|{prompt}|{response}".encode()).hexdigest()


class Judge:
    """Callable judge with an in-memory cache dict the caller may persist."""

    def __init__(self, settings=None, cache=None):
        self.model = settings.judge_model if settings else ""
        self.settings = settings
        self.cache = cache if cache is not None else {}
        self.id = f"ollama:{self.model}-{RUBRIC_VERSION}" if self.model else f"heuristic-{RUBRIC_VERSION}"
        self.fallbacks = 0

    def __call__(self, prompt, response):
        key = cache_key(self.id, prompt, response)
        if key in self.cache:
            return self.cache[key]
        if self.model:
            try:
                out = ollama(prompt, response, self.model, self.settings.ollama_url, self.settings.timeout_s)
            except Exception as e:  # network, timeout, malformed JSON
                log.warning("ollama judge failed (%s); heuristic fallback", e)
                self.fallbacks += 1
                return heuristic(prompt, response)  # not cached: retry LLM next run
        else:
            out = heuristic(prompt, response)
        self.cache[key] = out
        return out

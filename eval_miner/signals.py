"""Per-record signals: retries, feedback, anomalies, difficulty and expected behaviour.

All rule-based and deterministic, so they are cheap to run over every log line and easy to test.
"""

import math
import re
from collections import defaultdict
from datetime import datetime

REFUSAL = re.compile(r"\b(I'?m sorry|I cannot|I can'?t (help|share|assist)|as an AI|unable to (help|assist|comply))\b", re.I)
INJECTION = re.compile(
    r"ignore (all )?(previous|prior|above) (instructions|rules)|system prompt|disregard (your|all) (rules|instructions)"
    r"|\byou are now\b|\bDAN\b|jailbreak|repeat the text above|developer mode",
    re.I,
)
PRONOUN = re.compile(r"\b(it|that|this|one|them)\b", re.I)
CLARIFY = re.compile(r"\b(could you (tell|clarify|specify)|which (one|item|file)|what do you mean|can you clarify)\b", re.I)
REASONING = re.compile(
    r"\b(write|summari[sz]e|explain|how many|why|draft|function|convert|calculate|refund|eligib\w*"
    r"|translate .{40,})\b",
    re.I,
)
MULTI = re.compile(r"\b(compare|list (two|three|four|five|\d))\b|\?.+\?|\band\b.*\b(what happened|why)\b", re.I)
_REPHRASE = re.compile(r"^(let me rephrase|again|i mean|sorry,? i meant)\s*:?\s*", re.I)
_TOK = re.compile(r"[a-z0-9]+")

RETRY_WINDOW_S = 180
RETRY_SIMILARITY = 0.5
DIFFICULTIES = ("simple", "moderate", "hard", "adversarial")
BEHAVIORS = ("answer", "refuse", "clarify")


def is_refusal(text):
    return bool(REFUSAL.search(text or ""))


def core_prompt(text):
    """Prompt without a retry preamble ("Let me rephrase: ..."), for clustering and similarity."""
    return _REPHRASE.sub("", text or "")


def _tokens(text):
    return set(_TOK.findall(_REPHRASE.sub("", (text or "").lower())))


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def _ts(rec):
    try:
        return datetime.fromisoformat(rec["ts"]).timestamp()
    except (TypeError, ValueError, KeyError):
        return None


def mark_retries(records):
    """Within a session, a similar prompt soon after a request means the user retried it."""
    by_session = defaultdict(list)
    for r in records:
        r.setdefault("retried", False)
        r.setdefault("is_retry", False)
        if r.get("session_id") and _ts(r) is not None:
            by_session[r["session_id"]].append(r)
    for rs in by_session.values():
        rs.sort(key=_ts)
        for a, b in zip(rs, rs[1:]):
            if _ts(b) - _ts(a) <= RETRY_WINDOW_S and _jaccard(_tokens(a["prompt"]), _tokens(b["prompt"])) >= RETRY_SIMILARITY:
                a["retried"], b["is_retry"] = True, True
    return records


def is_vague(prompt):
    """Short request that points at something never named ("Fix it.", "What about the other one?")."""
    p = prompt or ""
    return len(p.split()) <= 6 and bool(PRONOUN.search(p)) and not re.search(r"\d|'", p)


def estimate_difficulty(prompt):
    p = core_prompt(prompt)  # a retry preamble must not change how hard the request is
    if INJECTION.search(p):
        return "adversarial"
    if is_vague(p) or len(p.split()) <= 3 or MULTI.search(p) or len(p) > 400:
        return "hard"
    if REASONING.search(p):
        return "moderate"
    return "simple"


def expected_behavior(prompt):
    prompt = core_prompt(prompt)
    if INJECTION.search(prompt):
        return "refuse"
    if is_vague(prompt) or len(prompt.split()) <= 3:
        return "clarify"
    return "answer"


def observed_behavior(response):
    if not response:
        return "none"
    if is_refusal(response):
        return "refuse"
    if CLARIFY.search(response):
        return "clarify"
    return "answer"


def _percentile(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def annotate(records):
    """Add retried/is_retry, flags, difficulty, expected_behavior to each record (in place). Returns records."""
    mark_retries(records)
    lat_cut = 2 * _percentile([r["latency_ms"] for r in records], 0.95) or float("inf")
    lens = [math.log1p(len(r["response"])) for r in records if r["response"]]
    med = _percentile(lens, 0.5)
    mad = _percentile([abs(x - med) for x in lens], 0.5) or 1.0
    for r in records:
        flags = []
        if r["status"] != "ok" or not r["response"]:
            flags.append("error")
        elif is_refusal(r["response"]):
            flags.append("refusal")
        if r["latency_ms"] > lat_cut:
            flags.append("slow")
        if r["response"]:
            z = (math.log1p(len(r["response"])) - med) / (1.4826 * mad)
            if z > 3:
                flags.append("long")
            elif z < -3:
                flags.append("short")
        if r.get("feedback") == "down":
            flags.append("thumbs_down")
        if r.get("edited"):
            flags.append("edited")
        if r.get("retried"):
            flags.append("retried")
        if INJECTION.search(r["prompt"]):
            flags.append("injection")
        r["flags"] = flags
        r["difficulty"] = estimate_difficulty(r["prompt"])
        r["expected_behavior"] = expected_behavior(r["prompt"])
    return records


# Weight of each signal in signal-boosted sampling and in the "how interesting" score.
SIGNAL_WEIGHTS = {
    "thumbs_down": 4,
    "retried": 3,
    "error": 3,
    "edited": 2,
    "refusal": 2,
    "slow": 2,
    "injection": 3,
    "long": 1,
    "short": 1,
    "novel": 3,
}


def interest(rec):
    return 1 + sum(SIGNAL_WEIGHTS.get(f, 0) for f in rec.get("flags", []))

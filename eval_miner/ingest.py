"""JSONL gateway logs -> normalized, redacted records."""
import hashlib

from .io import read_jsonl
from .redact import redact


def _prompt(line):
    """Plain `prompt`, or the last user turn of OpenAI-style `messages`."""
    if line.get("prompt"):
        return str(line["prompt"])
    for m in reversed(line.get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
            return str(m["content"])
    return None


def normalize(line):
    """Map one gateway log line to a record, or None if it carries no prompt."""
    raw = _prompt(line) if line.get("msg") == "request served" else None
    if not raw:
        return None
    prompt, h1 = redact(raw)
    response, h2 = redact(str(line.get("response") or ""))
    pii = {k: h1.get(k, 0) + h2.get(k, 0) for k in set(h1) | set(h2)}
    rid = line.get("request_id") or hashlib.sha1(f"{prompt}|{response}".encode()).hexdigest()[:12]
    return {
        "id": str(rid),
        "ts": line.get("ts"),
        "prompt": prompt,
        "response": response,
        "model": line.get("model") or line.get("tier") or "unknown",
        "provider": line.get("provider") or "unknown",
        "latency_ms": float(line.get("latency_ms") or 0),
        "status": line.get("status") or "ok",
        "team": line.get("team"),
        "pii_redacted": pii,
    }


def ingest(paths):
    """Read log files, return (records, stats). Dedupes by id."""
    seen, out = set(), []
    stats = {"lines": 0, "records": 0, "skipped": 0, "duplicates": 0, "pii": {}}
    for p in paths:
        for line in read_jsonl(p):
            stats["lines"] += 1
            rec = normalize(line)
            if rec is None:
                stats["skipped"] += 1
                continue
            if rec["id"] in seen:
                stats["duplicates"] += 1
                continue
            seen.add(rec["id"])
            for k, v in rec["pii_redacted"].items():
                stats["pii"][k] = stats["pii"].get(k, 0) + v
            out.append(rec)
    stats["records"] = len(out)
    return out, stats

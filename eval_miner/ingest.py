"""Log sources -> one normalized, redacted record schema.

Adapters:
  * JSON lines (self-healing-llm-gateway `request served` + `feedback` events, or any line with prompt/messages)
  * OpenTelemetry OTLP/JSON trace exports (gen_ai.* span attributes)
  * SQLite table reads:  sqlite:<path>?table=<name>

Everything is redacted here, before any record is written anywhere.
"""

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs

from .io import read_jsonl
from .redact import redact

FEEDBACK = {"up", "down", "edited"}
FIELDS = (
    "id",
    "ts",
    "session_id",
    "feature",
    "model",
    "provider",
    "system_prompt",
    "prompt",
    "response",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "status",
    "feedback",
    "edited",
    "pii_redacted",
)


def _messages(line):
    """(system_prompt, last user turn) from `prompt` or OpenAI-style `messages`."""
    msgs = [m for m in (line.get("messages") or []) if isinstance(m, dict)]
    system = next((str(m["content"]) for m in msgs if m.get("role") == "system" and m.get("content")), None)
    system = line.get("system_prompt") or system
    if line.get("prompt"):
        return system, str(line["prompt"])
    user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user" and m.get("content")), None)
    return system, user


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def normalize(line):
    """Map one log line to a record, or None if it is not a served LLM request."""
    if line.get("msg") not in (None, "request served"):
        return None
    system, raw = _messages(line)
    if not raw:
        return None
    pii = {}

    def clean(text):
        out, hits = redact(text or "")
        for k, v in hits.items():
            pii[k] = pii.get(k, 0) + v
        return out

    prompt, response = clean(raw), clean(str(line.get("response") or ""))
    usage = line.get("usage") if isinstance(line.get("usage"), dict) else {}
    rid = line.get("request_id") or line.get("id") or hashlib.sha1(f"{prompt}|{response}".encode(), usedforsecurity=False).hexdigest()[:12]
    return {
        "id": str(rid),
        "ts": line.get("ts"),
        "session_id": line.get("session_id"),
        "feature": line.get("feature") or line.get("team") or "unknown",
        "model": line.get("model") or line.get("tier") or "unknown",
        "provider": line.get("provider") or "unknown",
        "system_prompt": clean(system) if system else None,
        "prompt": prompt,
        "response": response,
        "latency_ms": float(line.get("latency_ms") or 0),
        "prompt_tokens": _int(usage.get("prompt_tokens", line.get("prompt_tokens"))),
        "completion_tokens": _int(usage.get("completion_tokens", line.get("completion_tokens"))),
        "status": line.get("status") or "ok",
        "feedback": line.get("feedback") if line.get("feedback") in ("up", "down") else None,
        "edited": bool(line.get("edited")),
        "pii_redacted": pii,
    }


# ------------------------------------------------------------------ adapters (each yields raw dict lines)


def _otel_value(v):
    for k in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if k in v:
            return v[k]
    return None


def _otel_spans(obj):
    for rs in obj.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            yield from ss.get("spans", [])


def read_otel(path):
    """OTLP/JSON export (one document, or one document per line) -> gateway-shaped lines."""
    text = Path(path).read_text(encoding="utf-8").strip()
    docs = [json.loads(text)] if text.startswith("{") and "\n{" not in text else list(read_jsonl(path))
    for doc in docs:
        for span in _otel_spans(doc):
            a = {kv["key"]: _otel_value(kv.get("value", {})) for kv in span.get("attributes", [])}
            if not a.get("gen_ai.prompt"):
                continue
            start, end = int(span.get("startTimeUnixNano", 0)), int(span.get("endTimeUnixNano", 0))
            yield {
                "msg": "request served",
                "request_id": a.get("request.id") or span.get("spanId"),
                "ts": datetime.fromtimestamp(start / 1e9, UTC).isoformat() if start else None,
                "session_id": a.get("session.id"),
                "feature": a.get("app.feature"),
                "model": a.get("gen_ai.request.model"),
                "provider": a.get("gen_ai.system"),
                "system_prompt": a.get("gen_ai.system_prompt"),
                "prompt": a.get("gen_ai.prompt"),
                "response": a.get("gen_ai.completion"),
                "latency_ms": (end - start) / 1e6 if end else 0,
                "prompt_tokens": a.get("gen_ai.usage.input_tokens"),
                "completion_tokens": a.get("gen_ai.usage.output_tokens"),
                "status": "error" if span.get("status", {}).get("code") == 2 else "ok",
                "feedback": a.get("app.feedback"),
            }


def read_sqlite(spec):
    """sqlite:<path>?table=<name> -> rows as dicts. Columns should use record field names."""
    path, _, query = spec[len("sqlite:") :].partition("?")
    table = parse_qs(query).get("table", ["llm_logs"])[0]
    if not table.replace("_", "").isalnum():
        raise ValueError(f"bad table name {table!r}")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        for row in con.execute(f"SELECT * FROM {table}"):  # noqa: S608 (validated identifier)
            yield dict(row)
    finally:
        con.close()


def source_lines(spec):
    spec = str(spec)
    if spec.startswith("sqlite:"):
        return read_sqlite(spec)
    if spec.startswith("otel:"):
        return read_otel(spec[len("otel:") :])
    return read_jsonl(spec)


def ts_key(ts):
    """Comparable UTC datetime for an ISO timestamp ('Z', offsets and naive all work), or None."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def ingest(sources, since=None):
    """Read sources, return (records, stats). Dedupes by id, merges feedback events, skips ts <= since.

    Feedback that arrives after its request was ingested on an earlier night comes back in
    stats["late_feedback"] ({request_id: [values]}) so the caller can update stored items."""
    seen, out, feedback = {}, [], {}
    since_key = ts_key(since)
    latest = None  # newest timestamp of anything consumed (requests and feedback) -> next watermark
    stats = {"lines": 0, "records": 0, "skipped": 0, "invalid": 0, "duplicates": 0, "old": 0, "feedback": 0, "pii": {}}
    for src in sources:
        for line in source_lines(src):
            stats["lines"] += 1
            if line.get("msg") == "feedback" and line.get("value") in FEEDBACK and line.get("request_id"):
                k = ts_key(line.get("ts"))
                if since_key and k and k <= since_key:
                    continue  # applied on an earlier night
                feedback.setdefault(str(line["request_id"]), set()).add(line["value"])
                stats["feedback"] += 1
                if k and (latest is None or k > ts_key(latest)):
                    latest = line["ts"]
                continue
            try:
                rec = normalize(line)
            except (TypeError, ValueError, AttributeError):
                stats["invalid"] += 1
                continue
            if rec is None:
                stats["skipped"] += 1
                continue
            k = ts_key(rec["ts"])
            if since_key and k and k <= since_key:
                stats["old"] += 1
                continue
            if rec["id"] in seen:
                stats["duplicates"] += 1
                continue
            seen[rec["id"]] = rec
            out.append(rec)
            if k and (latest is None or k > ts_key(latest)):
                latest = rec["ts"]
    for rec in out:
        fb = feedback.get(rec["id"], set())
        if "down" in fb:
            rec["feedback"] = "down"
        elif "up" in fb and rec["feedback"] is None:
            rec["feedback"] = "up"
        rec["edited"] = rec["edited"] or "edited" in fb
        for k, v in rec["pii_redacted"].items():
            stats["pii"][k] = stats["pii"].get(k, 0) + v
    stats["records"] = len(out)
    stats["late_feedback"] = {rid: sorted(v) for rid, v in feedback.items() if rid not in seen}
    stats["latest_ts"] = latest
    return out, stats

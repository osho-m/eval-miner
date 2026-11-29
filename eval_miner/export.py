"""Accepted review items -> immutable, versioned dataset (vN.jsonl + vN.manifest.json)."""
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .io import read_json

SCHEMA_VERSION = 2
_V = re.compile(r"^v(\d+)\.jsonl$")


def versions(ds_dir):
    ds_dir = Path(ds_dir)
    if not ds_dir.exists():
        return []
    return sorted(int(m.group(1)) for p in ds_dir.iterdir() if (m := _V.match(p.name)))


def to_row(item):
    rec, lab = item["record"], item["final_label"]
    return {
        "id": item["id"],
        "prompt": rec["prompt"],
        "system_prompt": rec.get("system_prompt"),
        "logged_response": rec["response"],
        "reference": lab.get("reference"),
        "rubric": lab.get("rubric", []),
        "must_contain": lab.get("must_contain", []),
        "must_not_contain": lab.get("must_not_contain", []),
        "expected_behavior": lab.get("expected_behavior", "answer"),
        "difficulty": lab.get("difficulty", item.get("difficulty")),
        "category": lab.get("category", item.get("category")),
        "quality": {"score": lab["score"], "pass": lab["pass"]},  # positive (pass) or negative (fail) case
        "label_source": "auto" if item["status"] == "auto" else "human",
        "confidence": lab.get("confidence"),
        "source": {k: rec.get(k) for k in ("ts", "feature", "model", "provider", "status", "latency_ms",
                                           "feedback", "flags")},
    }


def _fresh(rows, as_of, days=30):
    """Share of rows whose source request is at most `days` old at `as_of` (ISO timestamp)."""
    if not rows or not as_of:
        return None
    cutoff = datetime.fromisoformat(as_of) - timedelta(days=days)
    ok = [r for r in rows if r["source"]["ts"] and datetime.fromisoformat(r["source"]["ts"]) >= cutoff]
    return round(len(ok) / len(rows), 4)


def export(items, ds_dir, n_clusters, extra=None, as_of=None):
    """Write next version unless content equals the latest. Returns manifest dict."""
    ds_dir = Path(ds_dir)
    rows = sorted((to_row(i) for i in items), key=lambda r: r["id"])
    if not rows:
        raise ValueError("no accepted items to export; label or review the queue first")
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    digest = hashlib.sha256(body).hexdigest()
    have = versions(ds_dir)
    if have:
        latest = read_json(ds_dir / f"v{have[-1]}.manifest.json")
        if latest["sha256"] == digest:
            return {**latest, "unchanged": True}
    v = (have[-1] + 1) if have else 1
    ds_dir.mkdir(parents=True, exist_ok=True)
    cats = Counter(r["category"] for r in rows)
    manifest = {
        "version": f"v{v}",
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "as_of": as_of,
        "file": f"v{v}.jsonl",
        "sha256": digest,
        "count": len(rows),
        "added": len(rows) - (latest["count"] if have else 0),
        "polarity": {"positive": sum(r["quality"]["pass"] for r in rows),
                     "negative": sum(not r["quality"]["pass"] for r in rows)},
        "label_sources": dict(Counter(r["label_source"] for r in rows)),
        "categories": dict(sorted(cats.items())),
        "difficulty": dict(Counter(r["difficulty"] for r in rows)),
        "expected_behavior": dict(Counter(r["expected_behavior"] for r in rows)),
        "category_x_difficulty": dict(Counter(f"{r['category']}|{r['difficulty']}" for r in rows)),
        "freshness_30d": _fresh(rows, as_of),
        "cluster_coverage": {"clusters": n_clusters, "covered": len(cats),
                             "ratio": round(min(len(cats), n_clusters) / n_clusters, 4) if n_clusters else 0.0},
        "previous": f"v{have[-1]}" if have else None,
        **(extra or {}),
    }
    # "x" mode: never overwrite an existing version, even under a race.
    with (ds_dir / f"v{v}.jsonl").open("xb") as f:
        f.write(body)
    with (ds_dir / f"v{v}.manifest.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load(ds_dir, version=None):
    """Load (rows, manifest). Verifies the hash so tampered files fail loudly."""
    ds_dir = Path(ds_dir)
    have = versions(ds_dir)
    if not have:
        raise FileNotFoundError(f"no datasets in {ds_dir}")
    v = int(str(version).lstrip("v")) if version else have[-1]
    manifest = read_json(ds_dir / f"v{v}.manifest.json")
    body = (ds_dir / manifest["file"]).read_bytes()
    if hashlib.sha256(body).hexdigest() != manifest["sha256"]:
        raise ValueError(f"v{v} hash mismatch: dataset was modified after export")
    return [json.loads(line) for line in body.decode().splitlines() if line], manifest

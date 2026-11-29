"""Accepted review items -> immutable, versioned dataset (vN.jsonl + vN.manifest.json)."""
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .io import read_json

SCHEMA_VERSION = 1
_V = re.compile(r"^v(\d+)\.jsonl$")


def versions(ds_dir):
    ds_dir = Path(ds_dir)
    if not ds_dir.exists():
        return []
    return sorted(int(m.group(1)) for p in ds_dir.iterdir() if (m := _V.match(p.name)))


def to_row(item):
    rec = item["record"]
    return {
        "id": item["id"],
        "prompt": rec["prompt"],
        "reference": rec["response"],
        "label": item["final_label"],
        "cluster": item["cluster"],
        "reason": item["reason"],
        "source": {k: rec.get(k) for k in ("model", "provider", "team", "ts", "status", "latency_ms")},
    }


def export(items, ds_dir, n_clusters, extra=None):
    """Write next version unless content equals the latest. Returns manifest dict."""
    ds_dir = Path(ds_dir)
    rows = sorted((to_row(i) for i in items), key=lambda r: r["id"])
    if not rows:
        raise ValueError("no approved or edited items to export; review the queue first")
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    digest = hashlib.sha256(body).hexdigest()
    have = versions(ds_dir)
    if have:
        latest = read_json(ds_dir / f"v{have[-1]}.manifest.json")
        if latest["sha256"] == digest:
            return {**latest, "unchanged": True}
    v = (have[-1] + 1) if have else 1
    ds_dir.mkdir(parents=True, exist_ok=True)
    clusters = {r["cluster"] for r in rows}
    manifest = {
        "version": f"v{v}",
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "file": f"v{v}.jsonl",
        "sha256": digest,
        "count": len(rows),
        "labels": {"pass": sum(r["label"]["pass"] for r in rows), "fail": sum(not r["label"]["pass"] for r in rows)},
        "label_sources": dict(Counter(r["label"]["judge"] for r in rows)),
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "cluster_coverage": {"clusters": n_clusters, "covered": len(clusters),
                             "ratio": round(len(clusters) / n_clusters, 4) if n_clusters else 0.0},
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

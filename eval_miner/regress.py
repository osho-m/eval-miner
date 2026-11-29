"""Run a candidate against dataset vN, score with the judge, compare with the previous run, flag drops."""
import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .io import read_json, write_json

log = logging.getLogger(__name__)
DEFAULT_MAX_DROP = 0.05          # overall pass-rate drop that fails the run
DEFAULT_CLUSTER_MAX_DROP = 0.20  # per-cluster drop, only for clusters with >= MIN_CLUSTER items
MIN_CLUSTER = 3


def _u(key):
    """Deterministic uniform [0,1) from a string."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0x100000000


def candidate_fn(spec, settings=None):
    """spec: 'replay' | 'degrade:<rate>' | 'ollama:<model>'. Returns fn(row) -> response."""
    if spec == "replay":
        return lambda row: row["reference"]
    if spec.startswith("degrade:"):
        rate = float(spec.split(":", 1)[1])

        def degrade(row):
            ref = row["reference"]
            if _u(f"{spec}|{row['id']}") >= rate:
                return ref
            nums = list(re.finditer(r"-?\d+", ref))
            if nums:  # make the final number (the answer) wrong
                m = nums[-1]
                return ref[:m.start()] + str(int(m.group()) + 7) + ref[m.end():]
            return "I'm sorry, I cannot help with that request."
        return degrade
    if spec.startswith("ollama:"):
        model = spec.split(":", 1)[1]
        url = settings.ollama_url if settings else "http://localhost:11434"
        timeout = settings.timeout_s if settings else 60.0
        client = httpx.Client(timeout=timeout)

        def gen(row):
            try:
                r = client.post(f"{url}/api/chat", json={
                    "model": model, "stream": False, "options": {"temperature": 0, "seed": 0},
                    "messages": [{"role": "user", "content": row["prompt"]}]})
                r.raise_for_status()
                return r.json()["message"]["content"]
            except Exception as e:  # treat as an empty answer; judge scores it 1
                log.warning("generation failed for %s: %s", row["id"], e)
                return ""
        return gen
    raise ValueError(f"unknown candidate {spec!r}")


def run(rows, manifest, candidate, judge, runs_dir):
    """Score every row. Writes runs/<version>/<run_id>.json and returns the run dict."""
    fn = candidate_fn(candidate, judge.settings)
    results = []
    for row in rows:
        lab = judge(row["prompt"], fn(row))
        results.append({"id": row["id"], "cluster": row["cluster"], "score": lab["score"],
                        "pass": lab["pass"], "reason": lab["reason"]})
    ts = datetime.now(timezone.utc)
    run_dir = Path(runs_dir) / manifest["version"]
    # Sequence prefix, not just a timestamp: Windows clocks tick coarsely, so two fast runs could collide.
    seq = 1 + max((int(f.stem.split("-")[0]) for f in run_dir.glob("*.json")), default=0)
    out = {
        "run_id": f"{seq:05d}-{ts.strftime('%Y%m%dT%H%M%SZ')}",
        "created_at": ts.isoformat(),
        "dataset": manifest["version"],
        "dataset_sha256": manifest["sha256"],
        "candidate": candidate,
        "judge": judge.id,
        "summary": summarize(results),
        "results": results,
    }
    write_json(run_dir / f"{out['run_id']}.json", out)
    return out


def summarize(results):
    n = len(results)
    by = {}
    for r in results:
        c = by.setdefault(str(r["cluster"]), {"n": 0, "pass": 0})
        c["n"] += 1
        c["pass"] += r["pass"]
    for c in by.values():
        c["pass_rate"] = round(c["pass"] / c["n"], 4)
    return {
        "n": n,
        "pass_rate": round(sum(r["pass"] for r in results) / n, 4) if n else 0.0,
        "mean_score": round(sum(r["score"] for r in results) / n, 4) if n else 0.0,
        "clusters": dict(sorted(by.items(), key=lambda kv: int(kv[0]))),
    }


def previous_run(runs_dir, version, before_run_id):
    d = Path(runs_dir) / version
    ids = sorted(p.stem for p in d.glob("*.json") if p.stem < before_run_id) if d.exists() else []
    return read_json(d / f"{ids[-1]}.json") if ids else None


def compare(base, cur, max_drop=DEFAULT_MAX_DROP, cluster_max_drop=DEFAULT_CLUSTER_MAX_DROP):
    """Diff two runs on the same dataset. regression=True means the candidate got worse."""
    if base["dataset_sha256"] != cur["dataset_sha256"]:
        raise ValueError("runs are on different dataset contents; compare like with like")
    b, c = base["summary"], cur["summary"]
    drop = round(b["pass_rate"] - c["pass_rate"], 4)
    clusters = []
    for k, cc in c["clusters"].items():
        bc = b["clusters"].get(k)
        if bc and cc["n"] >= MIN_CLUSTER and bc["pass_rate"] - cc["pass_rate"] > cluster_max_drop:
            clusters.append({"cluster": int(k), "before": bc["pass_rate"], "after": cc["pass_rate"]})
    prev = {r["id"]: r for r in base["results"]}
    flips = [r["id"] for r in cur["results"] if r["id"] in prev and prev[r["id"]]["pass"] and not r["pass"]]
    fixed = [r["id"] for r in cur["results"] if r["id"] in prev and not prev[r["id"]]["pass"] and r["pass"]]
    reasons = []
    if drop > max_drop:
        reasons.append(f"pass rate dropped {drop:.1%} (> {max_drop:.0%})")
    if clusters:
        reasons.append(f"{len(clusters)} cluster(s) dropped > {cluster_max_drop:.0%}")
    return {
        "baseline": base["run_id"], "current": cur["run_id"],
        "pass_rate": {"before": b["pass_rate"], "after": c["pass_rate"], "drop": drop},
        "mean_score": {"before": b["mean_score"], "after": c["mean_score"]},
        "cluster_drops": clusters,
        "new_failures": flips,
        "fixed": fixed,
        "regression": bool(reasons),
        "reasons": reasons,
    }

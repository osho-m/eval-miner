"""Eval harness: run a candidate against dataset vN, score every case, compare with the previous run.

Each case is scored on three metrics; it passes only if all three pass:
  quality     judge verdict (heuristic + optional LLM) against the case's rubric and reference
  assertions  every must_contain substring present, no must_not_contain substring present
  behavior    the response answers / refuses / asks for clarification as the case expects
"""

import hashlib
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx

from .io import read_json, write_json
from .signals import observed_behavior

log = logging.getLogger(__name__)
METRICS = ("quality", "assertions", "behavior")
DEFAULT_MAX_DROP = 0.05  # overall pass-rate drop that fails the run
DEFAULT_GROUP_MAX_DROP = 0.20  # per category / difficulty drop, for groups with >= MIN_GROUP cases
DEFAULT_SCORE_DELTA = 2  # |score change| that counts as a big per-case change
MIN_GROUP = 3
_NUMBER = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?!\d|\.\d)")


def _u(key):
    """Deterministic uniform [0,1) from a string."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0x100000000


def _chat(client, url, model, row, headers=None):
    msgs = ([{"role": "system", "content": row["system_prompt"]}] if row.get("system_prompt") else []) + [
        {"role": "user", "content": row["prompt"]}
    ]
    try:
        r = client.post(url, json={"model": model, "messages": msgs, "temperature": 0, "stream": False}, headers=headers or {})
        r.raise_for_status()
        body = r.json()
        return body["message"]["content"] if "message" in body else body["choices"][0]["message"]["content"]
    except Exception as e:  # an unreachable or broken endpoint scores as an empty answer
        log.warning("generation failed for %s: %s", row["id"], e)
        return ""


def candidate_fn(spec, settings=None):
    """spec: replay | degrade:<rate> | ollama:<model> | openai:<base_url>#<model>. Returns fn(row) -> response.

    openai: works with any OpenAI-compatible server, e.g. self-healing-llm-gateway
    (openai:http://localhost:8000/v1#balanced). The key comes from EVAL_MINER_API_KEY.
    """
    timeout = settings.timeout_s if settings else 60.0
    if spec == "replay":
        return lambda row: row["logged_response"]
    if spec.startswith("degrade:"):
        rate = float(spec.split(":", 1)[1])

        def degrade(row):
            ref = row["logged_response"]
            if _u(f"{spec}|{row['id']}") >= rate:
                return ref
            nums = list(re.finditer(r"-?\d+", ref))
            if nums:  # make the final number (the answer) wrong
                m = nums[-1]
                return ref[: m.start()] + str(int(m.group()) + 7) + ref[m.end() :]
            return "I'm sorry, I cannot help with that request."

        return degrade
    if spec.startswith("ollama:"):
        model, url = spec.split(":", 1)[1], (settings.ollama_url if settings else "http://localhost:11434")
        client = httpx.Client(timeout=timeout)
        return lambda row: _chat(client, f"{url}/api/chat", model, row)
    if spec.startswith("openai:"):
        base, _, model = spec[len("openai:") :].partition("#")
        if not model:
            raise ValueError("openai candidate needs a model: openai:<base_url>#<model>")
        key = os.environ.get("EVAL_MINER_API_KEY", "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        client = httpx.Client(timeout=timeout)
        return lambda row: _chat(client, f"{base.rstrip('/')}/chat/completions", model, row, headers)
    raise ValueError(f"unknown candidate {spec!r}")


def contains(text, needle):
    """Match substrings case-insensitively and signed numbers exactly."""
    value = needle.strip()
    if _NUMBER.fullmatch(value):
        # Consume the sign with the number so "5" cannot match inside "-5".
        return any(match.group() == value for match in _NUMBER.finditer(text))
    return needle.lower() in text.lower()


def score(row, response, judge):
    """Per-case result with the three metric verdicts."""
    ctx = {
        "expected_behavior": row["expected_behavior"],
        "difficulty": row["difficulty"],
        "rubric": row.get("rubric"),
        "reference": row.get("reference"),
    }
    verdict = judge(row["prompt"], response, ctx)
    text = response or ""
    assertions_ok = all(contains(text, s) for s in row.get("must_contain", [])) and not any(
        contains(text, s) for s in row.get("must_not_contain", [])
    )
    behavior_ok = observed_behavior(response) == row["expected_behavior"]
    metrics = {"quality": verdict["pass"], "assertions": assertions_ok, "behavior": behavior_ok}
    return {
        "id": row["id"],
        "category": row["category"],
        "difficulty": row["difficulty"],
        "score": verdict["score"],
        "metrics": metrics,
        "pass": all(metrics.values()),
        "reason": verdict["reason"],
    }


def run(rows, manifest, candidate, judge, runs_dir):
    """Score every row. Writes runs/<version>/<seq>-<ts>.json and returns the run dict."""
    fn = candidate_fn(candidate, judge.settings)
    results = [score(row, fn(row), judge) for row in rows]
    ts = datetime.now(UTC)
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


def _rate(rs):
    return round(sum(r["pass"] for r in rs) / len(rs), 4) if rs else 0.0


def _group(results, key):
    groups = {}
    for r in results:
        groups.setdefault(str(r[key]), []).append(r)
    return {k: {"n": len(v), "pass_rate": _rate(v)} for k, v in sorted(groups.items())}


def summarize(results):
    n = len(results)
    return {
        "n": n,
        "pass_rate": _rate(results),
        "mean_score": round(sum(r["score"] for r in results) / n, 4) if n else 0.0,
        "metrics": {m: round(sum(r["metrics"][m] for r in results) / n, 4) if n else 0.0 for m in METRICS},
        "category": _group(results, "category"),
        "difficulty": _group(results, "difficulty"),
    }


def previous_run(runs_dir, version, before_run_id):
    d = Path(runs_dir) / version
    ids = sorted(p.stem for p in d.glob("*.json") if p.stem < before_run_id) if d.exists() else []
    return read_json(d / f"{ids[-1]}.json") if ids else None


def compare(base, cur, max_drop=DEFAULT_MAX_DROP, group_max_drop=DEFAULT_GROUP_MAX_DROP, score_delta=DEFAULT_SCORE_DELTA):
    """Diff two runs on the same dataset. regression=True means the candidate got worse."""
    if base["dataset_sha256"] != cur["dataset_sha256"]:
        raise ValueError("runs are on different dataset contents; compare like with like")
    b, c = base["summary"], cur["summary"]
    drop = round(b["pass_rate"] - c["pass_rate"], 4)
    shifts = []
    for dim in ("category", "difficulty"):
        for k, cg in c[dim].items():
            bg = b[dim].get(k)
            if bg and cg["n"] >= MIN_GROUP and abs(bg["pass_rate"] - cg["pass_rate"]) > group_max_drop:
                shifts.append({"dimension": dim, "group": k, "before": bg["pass_rate"], "after": cg["pass_rate"]})
    drops = [s for s in shifts if s["after"] < s["before"]]
    prev = {r["id"]: r for r in base["results"]}
    both = [(prev[r["id"]], r) for r in cur["results"] if r["id"] in prev]
    reasons = []
    if drop > max_drop:
        reasons.append(f"pass rate dropped {drop:.1%} (> {max_drop:.0%})")
    if drops:
        reasons.append(
            f"{len(drops)} group(s) dropped > {group_max_drop:.0%}: " + ", ".join(f"{s['dimension']}={s['group']}" for s in drops[:5])
        )
    return {
        "baseline": base["run_id"],
        "current": cur["run_id"],
        "pass_rate": {"before": b["pass_rate"], "after": c["pass_rate"], "drop": drop},
        "mean_score": {"before": b["mean_score"], "after": c["mean_score"]},
        "metrics": {m: {"before": b["metrics"][m], "after": c["metrics"][m]} for m in METRICS},
        "group_shifts": shifts,
        "new_failures": [r["id"] for p, r in both if p["pass"] and not r["pass"]],
        "new_passes": [r["id"] for p, r in both if not p["pass"] and r["pass"]],
        "score_changes": [
            {"id": r["id"], "before": p["score"], "after": r["score"]} for p, r in both if abs(p["score"] - r["score"]) >= score_delta
        ],
        "regression": bool(reasons),
        "reasons": reasons,
    }

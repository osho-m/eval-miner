"""Stage functions behind the CLI. Each reads/writes files under one data dir, so stages are restartable.

nightly = ingest new logs (watermark) -> annotate -> sample -> cluster -> label + dedupe + route -> export -> regress
"""

import json
import logging
from collections import Counter
from pathlib import Path

from . import export as ex
from . import labels, regress, sampling
from .cluster import DEFAULT_EPS, dbscan, name_clusters
from .embed import embed, near_duplicates
from .ingest import ingest, ts_key
from .io import read_json, read_jsonl, write_json, write_jsonl
from .judge import Judge
from .signals import annotate, core_prompt, interest
from .store import Store

log = logging.getLogger(__name__)


class Paths:
    def __init__(self, root):
        self.root = Path(root)
        self.state = self.root / "state.json"
        self.records = self.root / "records.jsonl"
        self.sample = self.root / "sample.jsonl"
        self.cluster_report = self.root / "cluster_report.json"
        self.db = self.root / "review.db"
        self.judge_cache = self.root / "judge_cache.json"
        self.datasets = self.root / "datasets"
        self.runs = self.root / "runs"
        self.history = self.root / "history.jsonl"


def _need(path, stage):
    if not Path(path).exists():
        raise SystemExit(f"missing {path}; run `{stage}` first")


def _state(p):
    return read_json(p.state) if p.state.exists() else {}


def _judge(p, settings):
    cache = read_json(p.judge_cache) if p.judge_cache.exists() else {}
    return Judge(settings, cache)


def apply_late_feedback(p, settings, late):
    """Feedback for requests ingested on earlier nights: update stored items and re-label the ones no
    human has decided yet (a late thumbs-down can pull an auto-accepted case back into the queue)."""
    store, judge, n = Store(p.db), None, 0
    for rid, values in late.items():
        item = store.apply_feedback(rid, values)
        if item is None:
            continue
        judge = judge or _judge(p, settings)
        store.upsert(item["record"], labels.build(item["record"], judge))
        n += 1
    if judge:
        write_json(p.judge_cache, judge.cache)
    return n


def run_ingest(p, sources, incremental=True, settings=None):
    """Ingest only lines newer than the watermark (unless incremental=False)."""
    state = _state(p)
    records, stats = ingest(sources, since=state.get("watermark") if incremental else None)
    annotate(records)
    write_jsonl(p.records, records)
    stamps = [t for t in (stats.pop("latest_ts"), state.get("watermark")) if ts_key(t)]
    if stamps:
        state["watermark"] = max(stamps, key=ts_key)
    write_json(p.state, state)
    late = stats.pop("late_feedback")
    stats["late_feedback_relabeled"] = apply_late_feedback(p, settings, late) if late and p.db.exists() else 0
    stats["flags"] = dict(Counter(f for r in records for f in r["flags"]))
    stats["watermark"] = state.get("watermark")
    return stats


def run_sample(p, mode="signal", n=200, seed=0):
    _need(p.records, "ingest")
    recs = list(read_jsonl(p.records))
    picked = sampling.sample(recs, n, mode, seed)
    write_jsonl(p.sample, picked)
    return {"mode": mode, "population": len(recs), "sampled": len(picked), "flags": dict(Counter(f for r in picked for f in r["flags"]))}


def balanced_anchors(store, total=2000, per_category=25):
    """Up to `per_category` known cases from every category (not the first N rows, which would favour
    categories that sort early), so every category can pass its name on."""
    by_cat = {}
    for it in store.list(limit=10**9):
        if it["status"] != "rejected" and len(by_cat.setdefault(it["category"], [])) < per_category:
            by_cat[it["category"]].append(it)
    return [it for items in by_cat.values() for it in items][:total]


def run_cluster(p, settings, eps=DEFAULT_EPS, min_samples=4, anchors=2000):
    """Cluster tonight's sample together with known dataset items, so category names stay stable:
    a cluster that contains known items inherits their majority category; others get new names."""
    _need(p.sample, "sample")
    recs = list(read_jsonl(p.sample))
    if not recs:
        raise SystemExit("nothing sampled")
    known = balanced_anchors(Store(p.db), anchors) if p.db.exists() else []
    texts = [core_prompt(r["prompt"]) for r in recs] + [core_prompt(it["record"]["prompt"]) for it in known]
    x, backend = embed(texts, settings)
    lab, eps = dbscan(x, eps=eps, min_samples=min_samples)
    fresh_names = name_clusters(texts, lab)
    names = {}
    for c in set(lab):
        inherited = Counter(it["category"] for it, lb in zip(known, lab[len(recs) :]) if lb == c and c != -1 and it["category"] != "novel")
        names[int(c)] = inherited.most_common(1)[0][0] if inherited else fresh_names[int(c)]
    for r, c in zip(recs, lab[: len(recs)]):
        r["cluster"], r["category"] = int(c), names[int(c)]
        if c == -1 and "novel" not in r["flags"]:
            r["flags"].append("novel")
    write_jsonl(p.sample, recs)
    sizes = Counter(r["category"] for r in recs)
    report = {
        "embedding": backend,
        "eps": eps,
        "clusters": len(set(lab) - {-1}),
        "noise": int((lab[: len(recs)] == -1).sum()),
        "anchored_on": len(known),
        "sizes": dict(sizes.most_common()),
        "examples": {cat: next(r["prompt"][:100] for r in recs if r["category"] == cat) for cat in sizes},
    }
    write_json(p.cluster_report, report)
    return report


def run_label(p, settings, budget=100, threshold=labels.AUTO_THRESHOLD, cap=50):
    """Label the most useful sampled records: skip known ids and near-duplicates, favour thin categories."""
    _need(p.sample, "cluster")
    store = Store(p.db)
    recs = [r for r in read_jsonl(p.sample) if "category" in r]
    existing = store.list(limit=10**9)
    known = {it["id"] for it in existing}
    fresh = [r for r in recs if r["id"] not in known]
    dup = near_duplicates([r["prompt"] for r in fresh], [it["record"]["prompt"] for it in existing])
    cands = [r for i, r in enumerate(fresh) if i not in dup]
    picked = prioritize(cands, Counter(it["category"] for it in existing if it["status"] != "rejected"), budget, cap)
    judge = _judge(p, settings)
    routed = Counter()
    for r in picked:
        routed[store.upsert(r, labels.build(r, judge, threshold))] += 1
    write_json(p.judge_cache, judge.cache)
    return {
        "candidates": len(recs),
        "already_known": len(recs) - len(fresh),
        "near_duplicates": len(dup),
        "labeled": len(picked),
        "auto_accepted": routed["auto"],
        "to_human": routed["pending"],
        "judge": judge.id,
        "judge_fallbacks": judge.fallbacks,
        "queue": store.stats(),
    }


def prioritize(cands, have, budget, cap=50):
    """Round-robin over categories, thinnest category first, most interesting record first within each.
    One huge cluster cannot eat the budget, under-covered categories fill first, and a category stops
    growing at `cap` cases (novel requests are exempt: each one is its own case)."""
    by_cat = {}
    for r in sorted(cands, key=lambda r: (-interest(r), r["id"])):
        room = cap - have[r["category"]] - len(by_cat.get(r["category"], []))
        if room > 0 or r["category"] == "novel":
            by_cat.setdefault(r["category"], []).append(r)
    order = sorted(by_cat, key=lambda c: (have[c], c))
    picked = []
    while len(picked) < budget and any(by_cat.values()):
        for c in order:
            if by_cat[c] and len(picked) < budget:
                picked.append(by_cat[c].pop(0))
    return picked


def approve_all(p, reviewer="bulk"):
    store = Store(p.db)
    for it in store.list("pending", limit=10**9):
        store.review(it["id"], "approve", reviewer=reviewer)
    return store.stats()


def run_export(p):
    _need(p.db, "label")
    n_clusters = read_json(p.cluster_report)["clusters"] if p.cluster_report.exists() else 0
    return ex.export(Store(p.db).accepted(), p.datasets, n_clusters, as_of=_state(p).get("watermark"))


def run_regress(p, settings, candidate, version=None, max_drop=regress.DEFAULT_MAX_DROP, group_max_drop=regress.DEFAULT_GROUP_MAX_DROP):
    rows, manifest = ex.load(p.datasets, version)
    judge = _judge(p, settings)
    cur = regress.run(rows, manifest, candidate, judge, p.runs)
    write_json(p.judge_cache, judge.cache)
    base = regress.previous_run(p.runs, manifest["version"], cur["run_id"])
    cmp = regress.compare(base, cur, max_drop, group_max_drop) if base else None
    return cur, cmp


def nightly(p, settings, sources, mode="signal", sample_size=200, budget=100, eps=DEFAULT_EPS, candidate=None, seed=0):
    """Whole pipeline for one night. Appends a line to history.jsonl for the growth dashboard."""
    out = {"ingest": run_ingest(p, sources, settings=settings)}
    if not out["ingest"]["records"]:
        return {**out, "skipped": "no new records"}
    out["sample"] = run_sample(p, mode, sample_size, seed)
    out["cluster"] = run_cluster(p, settings, eps)
    out["label"] = run_label(p, settings, budget)
    store = Store(p.db)
    try:
        out["export"] = run_export(p)
    except ValueError as e:  # nothing accepted yet
        out["export"] = {"error": str(e)}
    if candidate and "version" in out["export"]:
        cur, cmp = run_regress(p, settings, candidate)
        out["regress"] = {"summary": cur["summary"], "compare": cmp}
    m = out["export"]
    with p.history.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "watermark": out["ingest"]["watermark"],
                    "version": m.get("version"),
                    "count": m.get("count"),
                    "added": m.get("added"),
                    "label_sources": m.get("label_sources"),
                    "categories": m.get("categories"),
                    "difficulty": m.get("difficulty"),
                    "freshness_30d": m.get("freshness_30d"),
                    "queue": store.stats(),
                    "auto_accepted": out["label"]["auto_accepted"],
                    "to_human": out["label"]["to_human"],
                    "near_duplicates": out["label"]["near_duplicates"],
                },
                sort_keys=True,
            )
            + "\n"
        )
    return out

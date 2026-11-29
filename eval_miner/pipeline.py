"""Stage functions behind the CLI. Each reads/writes files under one data dir, so stages are restartable."""
import logging
from pathlib import Path

import numpy as np

from . import cluster as km
from . import export as ex
from . import regress as rg
from .embed import embed
from .ingest import ingest
from .io import read_json, read_jsonl, write_json, write_jsonl
from .judge import Judge
from .sample import coverage, select
from .store import Store

log = logging.getLogger(__name__)


class Paths:
    def __init__(self, root):
        self.root = Path(root)
        self.records = self.root / "records.jsonl"
        self.ingest_stats = self.root / "ingest_stats.json"
        self.selected = self.root / "selected.jsonl"
        self.cluster_report = self.root / "cluster_report.json"
        self.db = self.root / "review.db"
        self.judge_cache = self.root / "judge_cache.json"
        self.datasets = self.root / "datasets"
        self.runs = self.root / "runs"


def _need(path, stage):
    if not Path(path).exists():
        raise SystemExit(f"missing {path}; run `{stage}` first")


def run_ingest(p, log_paths):
    records, stats = ingest(log_paths)
    write_jsonl(p.records, records)
    write_json(p.ingest_stats, stats)
    return stats


def run_cluster(p, settings, k_max=12, seed=0):
    _need(p.records, "ingest")
    records = list(read_jsonl(p.records))
    if not records:
        raise SystemExit("no records to cluster")
    x, backend = embed([r["prompt"] for r in records], settings)
    k, labels, cents, scores = km.choose_k(x, k_max=k_max, seed=seed)
    sel = select(records, x, labels, cents)
    sizes = np.bincount(labels, minlength=k).tolist()
    report = {
        "embedding": backend, "k": int(k), "silhouette": scores, "sizes": sizes,
        "records": len(records), "selected": len(sel), "coverage": coverage(sel, k),
        "examples": {str(j): next((r["prompt"][:80] for r in sel if r["cluster"] == j and r["reason"] == "representative"), None)
                     for j in range(k)},
    }
    write_jsonl(p.selected, sel)
    write_json(p.cluster_report, report)
    return report


def run_label(p, settings):
    _need(p.selected, "cluster")
    cache = read_json(p.judge_cache) if p.judge_cache.exists() else {}
    judge = Judge(settings, cache)
    store = Store(p.db)
    n = 0
    for item in read_jsonl(p.selected):
        store.upsert(item, judge(item["prompt"], item["response"]))
        n += 1
    write_json(p.judge_cache, judge.cache)
    return {"labeled": n, "judge": judge.id, "fallbacks": judge.fallbacks, "queue": store.stats()}


def approve_all(p, reviewer="bulk"):
    store = Store(p.db)
    items = store.list("pending", limit=100000)
    for it in items:
        store.review(it["id"], "approve", reviewer=reviewer)
    return store.stats()


def run_export(p):
    _need(p.db, "label")
    n_clusters = read_json(p.cluster_report)["k"] if p.cluster_report.exists() else 0
    extra = {"ingest": read_json(p.ingest_stats)} if p.ingest_stats.exists() else None
    return ex.export(Store(p.db).accepted(), p.datasets, n_clusters, extra)


def run_regress(p, settings, candidate, version=None, max_drop=rg.DEFAULT_MAX_DROP,
                cluster_max_drop=rg.DEFAULT_CLUSTER_MAX_DROP):
    rows, manifest = ex.load(p.datasets, version)
    cache = read_json(p.judge_cache) if p.judge_cache.exists() else {}
    judge = Judge(settings, cache)
    cur = rg.run(rows, manifest, candidate, judge, p.runs)
    write_json(p.judge_cache, judge.cache)
    base = rg.previous_run(p.runs, manifest["version"], cur["run_id"])
    cmp = rg.compare(base, cur, max_drop, cluster_max_drop) if base else None
    return cur, cmp

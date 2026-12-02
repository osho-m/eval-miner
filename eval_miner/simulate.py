"""Two weeks of simulated production traffic through the nightly pipeline, scored against hidden truth.

Each simulated day:
  1. reviewers work through yesterday's human queue (bounded throughput, imperfect accuracy),
  2. the day's traffic is logged (synth),
  3. the nightly job runs (ingest -> sample -> cluster -> label/route/dedupe -> export).
At the end a known-bad candidate is run against the final dataset to show regression detection.

The ground truth comes from the generator and is used ONLY here, to measure the pipeline. Reviewer
decisions are simulated from it (with noise); in production they would come from people.
"""

import random
from collections import Counter

from . import pipeline, synth
from .io import read_jsonl, write_json
from .store import Store

REVIEWERS = {"rev-a": 0.95, "rev-b": 0.9}  # simulated reviewer accuracy
OVERLAP = 0.3  # share of items both reviewers label, for inter-annotator agreement


def _truth(p):
    out = {}
    for f in sorted((p.root / "truth").glob("*.jsonl")):
        out.update({t["id"]: t for t in read_jsonl(f)})
    return out


def review_queue(p, truth, capacity, rng):
    """Simulated reviewers clear up to `capacity` pending items, least confident first."""
    store = Store(p.db)
    done = 0
    for it in store.list("pending", limit=capacity, order="confidence"):
        t = truth.get(it["id"])
        if t is None:
            continue
        names = list(REVIEWERS) if rng.random() < OVERLAP else [rng.choice(list(REVIEWERS))]
        for name in names:
            verdict = t["pass"] if rng.random() < REVIEWERS[name] else not t["pass"]
            if verdict == it["auto_label"]["pass"]:
                store.review(it["id"], "approve", reviewer=name)
            else:
                store.review(
                    it["id"],
                    "edit",
                    {"pass": verdict, "score": 4 if verdict else 2, "reason": "reviewer corrected the auto label"},
                    reviewer=name,
                )
        done += 1
    return done


def _acc(pairs):
    pairs = list(pairs)
    return round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None


def measure(p, truth):
    store = Store(p.db)
    items = store.list(limit=10**9)
    acc = [it for it in items if it["status"] in ("auto", "approved", "edited") and it["id"] in truth]
    auto = [it for it in acc if it["status"] == "auto"]
    human = [it for it in acc if it["status"] != "auto"]
    cat_truth = {}
    for it in acc:
        cat_truth.setdefault(it["category"], Counter())[truth[it["id"]]["category"]] += 1
    purity = sum(c.most_common(1)[0][1] for k, c in cat_truth.items() if k != "novel") / max(
        1, sum(sum(c.values()) for k, c in cat_truth.items() if k != "novel")
    )
    novel_truth = [it for it in acc if truth[it["id"]]["category"] == "novel"]
    return {
        "dataset_cases": len(acc),
        "categories": len(cat_truth),
        "auto_accepted": len(auto),
        "human_reviewed": len(human),
        "auto_label_accuracy": _acc((it["final_label"]["pass"], truth[it["id"]]["pass"]) for it in auto),
        "auto_label_accuracy_on_human_routed": _acc((it["auto_label"]["pass"], truth[it["id"]]["pass"]) for it in human),
        "final_label_accuracy": _acc((it["final_label"]["pass"], truth[it["id"]]["pass"]) for it in acc),
        "difficulty_accuracy": _acc((it["difficulty"], truth[it["id"]]["difficulty"]) for it in acc),
        "behavior_accuracy": _acc((it["auto_label"]["expected_behavior"], truth[it["id"]]["expected_behavior"]) for it in acc),
        "category_purity": round(purity, 4),
        "novel_detected": f"{sum(it['category'] == 'novel' for it in novel_truth)}/{len(novel_truth)}",
        "drift_category_cases": sum(truth[it["id"]]["category"] == "refund" for it in acc),
        "review": store.review_metrics(),
    }


def simulate(
    p,
    settings,
    days=14,
    per_day=500,
    seed=7,
    sample_size=200,
    budget=60,
    capacity=25,
    bad_candidate="degrade:0.3",
    reviewers_stop_day=None,
    log=print,
):
    """reviewers_stop_day: simulated reviewers stop working from that day on, leaving a review backlog
    (the public demo uses this so visitors have a queue to work)."""
    rng = random.Random(seed)
    nights = []
    for day in range(days):
        truth = _truth(p)
        active = day and (reviewers_stop_day is None or day < reviewers_stop_day)
        reviewed = review_queue(p, truth, capacity, rng) if active else 0
        logs = p.root / "logs" / f"day{day:02d}.jsonl"
        synth.write(logs, per_day, seed, day, truth_path=p.root / "truth" / f"day{day:02d}.jsonl")
        out = pipeline.nightly(
            p, settings, sorted((p.root / "logs").glob("*.jsonl")), sample_size=sample_size, budget=budget, seed=seed + day
        )
        m = out.get("export", {})
        nights.append(
            {
                "day": day,
                "reviewed": reviewed,
                "new_records": out["ingest"]["records"],
                "auto": out["label"]["auto_accepted"],
                "to_human": out["label"]["to_human"],
                "dupes": out["label"]["near_duplicates"],
                "version": m.get("version"),
                "cases": m.get("count"),
                "categories": len(m.get("categories", {})),
            }
        )
        log(
            f"day {day:2d}: +{out['ingest']['records']} logs, {out['label']['auto_accepted']} auto, "
            f"{out['label']['to_human']} to review, {reviewed} reviewed -> {m.get('version')} ({m.get('count')} cases)"
        )
    truth = _truth(p)
    if reviewers_stop_day is None:
        review_queue(p, truth, capacity, rng)
    final = pipeline.run_export(p)
    report = {
        "nights": nights,
        "final_dataset": {
            k: final.get(k)
            for k in ("version", "count", "categories", "difficulty", "expected_behavior", "label_sources", "polarity", "freshness_30d")
        },
        "quality": measure(p, truth),
    }
    base, _ = pipeline.run_regress(p, settings, "replay")
    bad, cmp = pipeline.run_regress(p, settings, bad_candidate)
    report["regression_demo"] = {
        "baseline": base["summary"]["pass_rate"],
        "candidate": bad_candidate,
        "candidate_pass_rate": bad["summary"]["pass_rate"],
        "flagged": cmp["regression"],
        "reasons": cmp["reasons"],
        "new_failures": len(cmp["new_failures"]),
    }
    write_json(p.root / "sim_report.json", report)
    return report

"""Pick per-cluster representative + edge cases, plus global anomalies."""
import re

import numpy as np

REFUSAL = re.compile(r"\b(I'?m sorry|I cannot|I can'?t help|as an AI|unable to (help|assist|comply))\b", re.I)


def is_refusal(text):
    return bool(REFUSAL.search(text or ""))


def select(records, x, labels, centroids, per_cluster_edges=1):
    """Return records annotated with cluster + why picked. One row per record; representative beats edge tags."""
    picked = {}

    def take(i, reason):
        if i not in picked:
            picked[i] = reason

    for j in range(len(centroids)):
        members = np.flatnonzero(labels == j)
        if not len(members):
            continue
        d = ((x[members] - centroids[j]) ** 2).sum(1)
        order = members[np.argsort(d, kind="stable")]
        take(int(order[0]), "representative")
        for i in order[::-1][:per_cluster_edges]:
            take(int(i), "edge:outlier")
    lat = np.array([r["latency_ms"] for r in records], dtype=float)
    lat_cut = float(np.percentile(lat, 95)) * 2 if len(lat) else float("inf")
    for i, r in enumerate(records):
        if r["status"] != "ok" or not r["response"]:
            take(i, "edge:error")
        elif is_refusal(r["response"]):
            take(i, "edge:refusal")
        elif r["latency_ms"] > lat_cut:
            take(i, "edge:latency")
    out = []
    for i in sorted(picked):
        out.append({**records[i], "cluster": int(labels[i]), "reason": picked[i]})
    return out


def coverage(selected, n_clusters):
    hit = {r["cluster"] for r in selected}
    return {"clusters": n_clusters, "covered": len(hit), "ratio": round(len(hit) / n_clusters, 4) if n_clusters else 0.0}

"""Pure-numpy clustering: density-based (DBSCAN, noise = novel requests) and k-means with silhouette."""

import math
import re
from collections import Counter

import numpy as np


def kmeans(x, k, seed=0, iters=100):
    """k-means++ init + Lloyd. Returns (labels, centroids)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    cent = [x[rng.integers(n)]]
    d2 = ((x - cent[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
        cent.append(x[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((x - cent[-1]) ** 2).sum(1))
    c = np.array(cent)
    labels = np.full(n, -1)
    for _ in range(iters):
        new = _dist2(x, c).argmin(1)
        if (new == labels).all():
            break
        labels = new
        for j in range(k):
            m = labels == j
            c[j] = x[m].mean(0) if m.any() else x[rng.integers(n)]
    return labels, c


def _dist2(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0)


def silhouette(x, labels, max_n=1500, seed=0):
    """Mean silhouette, subsampled for O(n^2) safety."""
    idx = np.arange(len(x))
    if len(x) > max_n:
        idx = np.random.default_rng(seed).choice(len(x), max_n, replace=False)
    x, labels = x[idx], labels[idx]
    ks = np.unique(labels)
    if len(ks) < 2:
        return -1.0
    d = np.sqrt(_dist2(x, x))
    s = np.zeros(len(x))
    for i in range(len(x)):
        same = labels == labels[i]
        if same.sum() <= 1:
            continue  # singleton -> 0 by convention
        a = d[i, same].sum() / (same.sum() - 1)
        b = min(d[i, labels == k].mean() for k in ks if k != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(x, k_min=2, k_max=12, seed=0, tol=0.05):
    """Try k in range, pick by silhouette. Returns (k, labels, centroids, scores)."""
    n = len(x)
    if n < 3:
        return 1, np.zeros(n, dtype=int), x.mean(0, keepdims=True) if n else x, {}
    k_max = max(k_min, min(k_max, n // 3))
    fits, scores = {}, {}
    for k in range(k_min, k_max + 1):
        fits[k] = kmeans(x, k, seed=seed)
        scores[k] = round(silhouette(x, fits[k][0], seed=seed), 4)
    # Silhouette keeps creeping up on templated traffic; prefer the smallest k within `tol` of the best.
    top = max(scores.values())
    k = min(k for k, s in scores.items() if s >= top * (1 - tol))
    return k, fits[k][0], fits[k][1], scores


# ------------------------------------------------------------------ density clustering (HDBSCAN-lite)


def _cos_dist(x):
    return np.clip(1.0 - x @ x.T, 0.0, 2.0)


# Swept on held-out synthetic seeds (11, 23): at 0.55 clusters stay 100% pure on varied traffic and
# >= 84% pure on narrow, templated traffic; above that, single-link chaining starts merging topics.
DEFAULT_EPS = 0.55


def dbscan(x, eps=DEFAULT_EPS, min_samples=4):
    """Cosine DBSCAN on L2-normalized rows. Returns (labels with -1 = noise, eps used)."""
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=int), eps
    nb = _cos_dist(x) <= eps
    core = nb.sum(1) >= min_samples
    labels = np.full(n, -1)
    c = 0
    for i in np.flatnonzero(core):
        if labels[i] != -1:
            continue
        labels[i] = c
        stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue  # border point: joins, does not expand
            for k in np.flatnonzero(nb[j] & (labels == -1)):
                labels[k] = c
                stack.append(k)
        c += 1
    return labels, eps


STOP = set(
    """a an the is are was were be to of and or in on for with what how who why can could would should
you your i my me we our it its this that these those do does did please let rephrase from about into as at by
has have had will just more now than then there their they them his her he she new still get""".split()
)
_W = re.compile(r"[a-z][a-z]+")


def name_clusters(texts, labels, top=3):
    """Name each cluster by its most distinctive words (class-based TF-IDF). Noise is 'novel'."""
    words = [[w for w in _W.findall(t.lower()) if w not in STOP] for t in texts]
    df = Counter(w for ws in words for w in set(ws))
    n = len(texts)
    names = {-1: "novel"}
    for c in sorted(set(labels) - {-1}):
        idx = [i for i, lb in enumerate(labels) if lb == c]
        tf = Counter(w for i in idx for w in set(words[i]))
        score = {w: (cnt / len(idx)) * math.log(1 + n / df[w]) for w, cnt in tf.items() if cnt / len(idx) >= 0.3}
        best = sorted(score, key=lambda w: (-score[w], w))[:top]
        if not best:  # all stop words ("What is 12 + 30?"): name by the shared template instead
            tmpl = Counter(re.sub(r"\d+", "n", texts[i].lower()) for i in idx).most_common(1)[0][0]
            best = re.findall(r"[a-z]+|n", tmpl)[:4]
        names[int(c)] = "-".join(best) if best else f"cluster-{c}"
    # Two clusters can share a name; suffix keeps them distinct.
    seen = Counter()
    for c in sorted(names):
        base = names[c]
        seen[base] += 1
        if seen[base] > 1:
            names[c] = f"{base}-{seen[base]}"
    return names

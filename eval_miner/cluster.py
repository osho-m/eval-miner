"""Pure-numpy k-means (cosine via normalized vectors) with k picked by silhouette."""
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

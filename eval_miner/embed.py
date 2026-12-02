"""Text -> L2-normalized vectors. Ollama embeddings if configured, else deterministic hashed TF-IDF."""

import hashlib
import logging
import re

import httpx
import numpy as np

log = logging.getLogger(__name__)
DIM = 1024
_WORD = re.compile(r"[a-z]+")
_NUM = re.compile(r"\d+")
_WORDNUM = re.compile(r"[a-z]+|\d+")


def _features(text, keep_numbers=False):
    """Word unigrams + char 3-grams. By default numbers collapse to one token so 12+30 and 55+7 look alike
    (good for clustering); dedupe keeps them, so different questions of one template stay distinct."""
    t = text.lower() if keep_numbers else _NUM.sub("0", text.lower())
    word_re = _WORDNUM if keep_numbers else _WORD
    words = word_re.findall(t)
    feats = [f"w:{w}" for w in words]
    for w in words:
        p = f"^{w}$"
        feats += [f"c:{p[i : i + 3]}" for i in range(len(p) - 2)]
    return feats


def _bucket(feat):
    return int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=4).digest(), "little") % DIM


def hashed(texts, keep_numbers=False):
    """Hashed bag-of-features with sublinear tf and idf over the batch."""
    tf = np.zeros((len(texts), DIM), dtype=np.float64)
    for i, text in enumerate(texts):
        for f in _features(text, keep_numbers):
            tf[i, _bucket(f)] += 1.0
    tf = np.log1p(tf)
    df = (tf > 0).sum(axis=0)
    idf = np.log((1 + len(texts)) / (1 + df)) + 1.0
    return _normalize(tf * idf)


def _normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def ollama(texts, model, url, timeout_s=60.0, batch=32):
    out = []
    with httpx.Client(timeout=timeout_s) as c:
        for i in range(0, len(texts), batch):
            r = c.post(f"{url}/api/embed", json={"model": model, "input": texts[i : i + batch]})
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
    return _normalize(np.asarray(out, dtype=np.float64))


def embed(texts, settings=None):
    """Returns (matrix, backend_name). Falls back to hashed on any Ollama failure."""
    if settings and settings.embed_model:
        try:
            return ollama(texts, settings.embed_model, settings.ollama_url, settings.timeout_s), f"ollama:{settings.embed_model}"
        except Exception as e:  # network, model missing, bad payload
            log.warning("ollama embed failed (%s); using hashed embeddings", e)
    return hashed(texts), "hashed-tfidf"


def near_duplicates(new, existing, threshold=0.92):
    """Indexes of `new` texts with cosine similarity > threshold to an existing text or an earlier kept new one.
    Embedded together so idf weights are shared."""
    if not new:
        return set()
    x = hashed(list(existing) + list(new), keep_numbers=True)
    old, fresh = x[: len(existing)], x[len(existing) :]
    # One matrix product against the whole dataset; only the (small) nightly batch is compared pairwise.
    dup = set(np.flatnonzero((fresh @ old.T).max(axis=1) > threshold).tolist()) if len(old) else set()
    kept = []
    for i in range(len(fresh)):
        if i in dup:
            continue
        if kept and float((fresh[kept] @ fresh[i]).max()) > threshold:
            dup.add(i)
        else:
            kept.append(i)
    return dup

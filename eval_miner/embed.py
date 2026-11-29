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


def _features(text):
    """Word unigrams + char 3-grams. Numbers collapse to one token so 12+30 and 55+7 look alike."""
    t = _NUM.sub("0", text.lower())
    words = _WORD.findall(t)
    feats = [f"w:{w}" for w in words]
    for w in words:
        p = f"^{w}$"
        feats += [f"c:{p[i:i + 3]}" for i in range(len(p) - 2)]
    return feats


def _bucket(feat):
    return int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=4).digest(), "little") % DIM


def hashed(texts):
    """Hashed bag-of-features with sublinear tf and idf over the batch."""
    tf = np.zeros((len(texts), DIM), dtype=np.float64)
    for i, text in enumerate(texts):
        for f in _features(text):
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
            r = c.post(f"{url}/api/embed", json={"model": model, "input": texts[i:i + batch]})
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

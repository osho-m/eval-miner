"""Three sampling modes over annotated records. All seeded and deterministic."""

import random
from collections import defaultdict

from .signals import interest

MODES = ("uniform", "stratified", "signal")
STRATA = ("feature", "model", "status")


def uniform(records, n, seed=0):
    if n >= len(records):
        return list(records)
    return random.Random(seed).sample(list(records), n)


def stratified(records, n, keys=STRATA, seed=0):
    """Proportional allocation per stratum, at least one per stratum when the budget allows."""
    if n >= len(records):
        return list(records)
    r = random.Random(seed)
    groups = defaultdict(list)
    for rec in records:
        groups[tuple(rec.get(k) for k in keys)].append(rec)
    keys_sorted = sorted(groups, key=str)
    floor = 1 if n >= len(groups) else 0
    alloc = {k: max(floor, int(n * len(groups[k]) / len(records))) for k in keys_sorted}
    # Hand out what rounding left over to the largest strata, or trim from them if the floor overshot.
    order = sorted(keys_sorted, key=lambda k: -len(groups[k]))
    i = 0
    while sum(alloc.values()) != n and i < 10 * len(order):
        k = order[i % len(order)]
        if sum(alloc.values()) < n and alloc[k] < len(groups[k]):
            alloc[k] += 1
        elif sum(alloc.values()) > n and alloc[k] > floor:
            alloc[k] -= 1
        i += 1
    out = []
    for k in keys_sorted:
        out += r.sample(groups[k], min(alloc[k], len(groups[k])))
    return out


def signal(records, n, seed=0):
    """Weighted sampling without replacement (Efraimidis-Spirakis): bad feedback, retries, errors oversampled."""
    if n >= len(records):
        return list(records)
    r = random.Random(seed)
    keyed = sorted(records, key=lambda rec: r.random() ** (1.0 / interest(rec)), reverse=True)
    return keyed[:n]


def sample(records, n, mode="signal", seed=0):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return {"uniform": uniform, "stratified": stratified, "signal": signal}[mode](records, n, seed=seed)

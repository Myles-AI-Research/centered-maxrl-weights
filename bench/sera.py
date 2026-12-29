"""Historical SERA allocation for 32 prompts and 256 responses.

Independent implementation of Chen et al., arXiv:2609.36552v1, Sec. 3
and Appendix C. Each row describes one batch in its original order.
"""

import numpy as np

B, N, MINIMUM, CAP = 32, 8, 2, 32
BUDGET = B * N
THRESHOLD = .05
MIN_ACTIVE = (BUDGET + CAP - 1) // CAP


def mixed(p, count):
    return 1 - (1 - p) ** count - p ** count


def allocate(p, active):
    """Solve Eq. 35 within bounds and then complete Eqs. 36-38."""
    h = -np.log1p(-p)
    low = np.log(.5 * h.min(axis=1, keepdims=True))
    high = np.log(2 * CAP * h.max(axis=1, keepdims=True))
    for _ in range(100):
        mid = (low + high) / 2
        real = np.clip(1 + np.exp(mid) / h, MINIMUM, CAP)
        under = (real * active).sum(axis=1, keepdims=True) <= BUDGET
        low = np.where(under, mid, low)
        high = np.where(under, high, mid)
    level = np.exp(low)
    count = np.floor(np.clip(1 + level / h, MINIMUM, CAP)).astype(int) * active
    at_capacity = (active.sum(axis=1) * CAP == BUDGET)
    count[at_capacity] = CAP * active[at_capacity]
    remaining = BUDGET - count.sum(axis=1, keepdims=True)
    target = -np.expm1(-level)
    gap = 1 - (1 - p) ** (count - 1) - target
    next_gap = 1 - (1 - p) ** count - target
    cost = np.where(active & (count < CAP), next_gap ** 2 - gap ** 2, np.inf)
    rank = np.argsort(np.argsort(cost, axis=1, kind="stable"), axis=1)
    count += (rank < remaining)
    assert np.all(count.sum(axis=1) == BUDGET)
    assert np.all(np.where(active, (count >= MINIMUM) & (count <= CAP), count == 0))
    return count


def choose(p):
    """Algorithm 2. All prompt histories are available after epoch 1."""
    assert p.shape[1] == B and np.all((p > 0) & (p < 1))
    observable = mixed(p, CAP)
    rank = np.argsort(np.argsort(-observable, axis=1, kind="stable"), axis=1)
    lo = np.full(len(p), MIN_ACTIVE)
    hi = (observable >= THRESHOLD).sum(axis=1)
    best = np.zeros_like(rank)
    while np.any(lo <= hi):
        rows = np.flatnonzero(lo <= hi)
        size = (lo[rows] + hi[rows]) // 2
        active = rank[rows] < size[:, None]
        counts = allocate(p[rows], active)
        ok = np.all(~active | (mixed(p[rows], counts) >= THRESHOLD - 1e-12), axis=1)
        best[rows[ok]] = counts[ok]
        lo[rows[ok]] = size[ok] + 1
        hi[rows[~ok]] = size[~ok] - 1
    fallback = best.sum(axis=1) == 0
    # Here the capacity fallback has only one feasible choice of counts.
    best[fallback] = CAP * (rank[fallback] < MIN_ACTIVE)
    assert np.all(best.sum(axis=1) == BUDGET)
    return best

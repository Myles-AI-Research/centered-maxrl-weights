"""Independent small checks for the rollout experiment. Run with assertions on."""

from itertools import combinations_with_replacement
import math
from pathlib import Path
import runpy

import train as t
import numpy as np

import sera


def reference(method, k, n, positive_sum, total):
    if method in t.GAMMA:
        gamma = t.GAMMA[method]
        beta = (math.gamma(n + gamma) * math.gamma(k) /
                (math.gamma(n) * math.gamma(k + gamma))) if k else 0.
        return (beta * positive_sum - (0 if method == "Direct10" else total)) / n
    if k == 0 or k == n:
        return 0.
    a = 1 if method == "SERA" else t.WEIGHTS[method][k-1]
    return a * ((n / k - 1) * positive_sum - (total - positive_sum)) / n


def finite_sum(task, i):
    """Enumerate answer multisets with their full multinomial multiplicities."""
    values, valid, feature, _ = t.make_data(task, 1)
    x, z, f = values[i], valid[i], feature[i]
    theta = np.array([2.1, -.7])
    prob, score = t.policy(theta[None, :], x[None, :], np.array([f]))
    p = np.exp((theta[0] + f * theta[1]) * x)
    p /= sum(p)
    s = x - sum(p * x)
    np.testing.assert_allclose(prob[0, 0], p, atol=2e-15)
    np.testing.assert_allclose(score[0, 0], s, atol=2e-15)
    g = sum(p[z] * s[z]) / sum(p[z])
    exact = np.array([g, f * g])

    def loss(w):
        terms = [math.exp((w[0] + f * w[1]) * v) for v in x]
        return math.log(sum(e for e, ok in zip(terms, z) if ok) / sum(terms))

    differences = [(loss(theta + v) - loss(theta - v)) / 2e-5 for v in np.eye(2) * 1e-5]
    np.testing.assert_allclose(differences, exact, rtol=0, atol=1e-9)
    records = []
    for actions in combinations_with_replacement(range(len(x)), t.N):
        counts = [actions.count(j) for j in range(len(x))]
        k = sum(c for c, ok in zip(counts, z) if ok)
        ways = math.factorial(t.N) // math.prod(math.factorial(c) for c in counts)
        mass = ways * math.prod(q ** c for q, c in zip(p, counts))
        pos = sum(c * d for c, d, ok in zip(counts, s, z) if ok)
        records.append((mass, k, pos, sum(c * d for c, d in zip(counts, s))))
    assert math.isclose(sum(row[0] for row in records), 1., abs_tol=1e-12)
    for method in t.METHODS:
        law = [(mass, reference(method, k, t.N, pos, total)) for mass, k, pos, total in records]
        mean = math.fsum(w * y for w, y in law)
        var = math.fsum(w * (y - mean)**2 for w, y in law)
        actual = t.moments(method, prob, score, z[None, :], np.array([[t.N]]))
        np.testing.assert_allclose(np.ravel(actual), [sum(p[z]), g, mean, var],
                                   rtol=0, atol=2e-13)
    return len(records)


def check_sampler():
    """Rebuild each answer, its verifier result and its score without grouping tricks."""
    values, valid, feature, _ = t.make_data("B", 1)
    prob, score = t.policy(np.array([[1.3, .6]]), values[:32], feature[:32])
    draws = t.rng(43).random((1, 256))
    for method in t.METHODS:
        counts = np.array([[8] * 32])
        if method == "SERA":
            counts = np.array([[0] * 4 + [2] * 8 + [8] * 16 + [16, 32, 32, 32]])
        update, k = t.sample(method, prob, score, valid[:32], counts, draws)
        offset = 0
        for j, n in enumerate(counts[0]):
            answers = np.searchsorted(prob[0, j].cumsum(), draws[0, offset:offset+n], side="right")
            offset += n
            ok = valid[j, answers]
            assert int(sum(ok)) == k[0, j]
            scores = score[0, j, answers]
            value = reference(method, int(sum(ok)), int(n), sum(scores[ok]), sum(scores))
            assert abs(value - update[0, j]) < 2e-14
        assert offset == 256
    scores = np.array([[.2, .3]])
    k = np.array([[0, 8]])
    n = np.full_like(k, 8)
    for method in t.METHODS:
        got = t.group_updates(method, n, k, np.array([[0., .3]]), scores)
        want = np.array([[reference(method, 0, 8, 0., .2), reference(method, 8, 8, .3, .3)]])
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)


def check_allocator():
    """Exercise uniform, historical, threshold and capacity cases."""
    p = t.rng(733).uniform(.03, .95, size=(12, 32))
    actual = sera.allocate(p, np.ones_like(p, dtype=bool))
    for row, expected in zip(p, actual):
        # Independent bisection on a linear scale, scalar marginal calculations.
        h = [-math.log(1 - x) for x in row]
        lo, hi = 0., 32 * max(h)
        for _ in range(80):
            mid = (lo + hi) / 2
            total = sum(min(max(1 + mid / x, 2), 32) for x in h)
            if total > 256:
                hi = mid
            else:
                lo = mid
        counts = [int(min(max(1 + lo / x, 2), 32)) for x in h]
        delta = [((math.exp(-lo) - (1 - x)**n)**2 -
                  (math.exp(-lo) - (1 - x)**(n-1))**2, j)
                 for j, (x, n) in enumerate(zip(row, counts)) if n < 32]
        for _, j in sorted(delta)[:256 - sum(counts)]:
            counts[j] += 1
        np.testing.assert_array_equal(counts, expected)
    p = np.array([[.5]*32, [1e-6]*32, [.5]*16 + [1e-7]*16])
    counts = sera.choose(p)
    np.testing.assert_array_equal(counts[0], [8]*32)
    np.testing.assert_array_equal(counts[1], [32]*8 + [0]*24)
    np.testing.assert_array_equal(counts[2], [16]*16 + [0]*16)


def check_tables():
    assert abs((1 - t.BETA) - .1193) < .0001
    witnesses = Path(__file__).resolve().parent.parent / "finite" / "witnesses.py"
    if witnesses.is_file():
        data = runpy.run_path(str(witnesses))
        for method, name in {"V2": "cap_2", "V4": "cap_4", "Positive": "nonnegative",
                             "Signed": "signed"}.items():
            weights = [x / data["SCALE"] for x in data["TABLES"][name][0]]
            np.testing.assert_array_equal(weights, t.WEIGHTS[method])
        print("Compared four tables to finite/witnesses.py.")
    else:
        print("Optional comparison to finite/witnesses.py skipped.")


def run():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    check_tables()
    for task in "AB":
        sizes = [finite_sum(task, i) for i in (0, 16)]
        print(f"{task} finite sums verified over {sizes} multisets per method.")
    check_sampler()
    check_allocator()
    print("Sampling, gradients, allocation and estimator checks passed.")


if __name__ == "__main__":
    run()

"""Projected SGD on two one-answer tasks with an exact rank verifier."""

import math
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import sera

B, N = sera.B, sera.N
EPOCHS, BATCHES = 12, 8
RATES = 2. ** np.arange(-8, 5)
SCALE = 2 / (2 - .9 ** 7)
BETA = 1.4 / (1.4 + .9 ** 7 * (6/7) ** 6)
WEIGHTS = {
    "MaxRL": [1.] * 7,
    "Scale": [SCALE] * 7,
    "One": [1.89] + [1.] * 6,
    "Joint": [BETA * 16 / 7] + [BETA] * 6,
    "V2": [1.940271521859888, 1.046799017008949, 0.609360481736446,
           0.526956453363282, 1.182831085248214, 1.430255813940668, 0.867151876027905],
    "Positive": [2.510669750376249, 0., 0.371304192144567, 2.603382059240500,
                 0., 1.149599478077632, 1.045190043176023],
    "V4": [2.778785279731272, -0.932345957126729, 1.829717381330960,
           1.554173026818556, 0.153145004228088, 1.353513947741090, 0.964135558085743],
    "Signed": [3.161618318528473, -2.445279904291951, 4.829093841542934,
               -1.814798108033935, 2.267444841731374, 0.702781117469742, 1.020419617883758],
}
GAMMA = {"CV05": .5, "CV10": 1., "CV15": 1.5, "Direct10": 1.}
METHODS = [*WEIGHTS, "SERA", *GAMMA]
COMB = np.array([[math.comb(n, k) for k in range(sera.CAP + 1)]
                 for n in range(sera.CAP + 1)], dtype=float)


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def make_data(task, split, seed_offset=0):
    """Draw values and build an exact verifier for every possible answer."""
    source = rng((7100 if task == "A" else 7200) + seed_offset + split)
    size = 1024 if split == 3 else 256
    hard = np.arange(size) % B < (4 if task == "A" else 8)
    if task == "A":
        values = source.uniform(0, .03, (size, 2)) + np.array([0, .97])
        values = np.take_along_axis(values, source.random(values.shape).argsort(axis=1), axis=1)
        feature = np.zeros(size)
        accepted = 1
    else:
        assert task == "B"
        values = source.uniform(0, .95, (size, 8))
        feature = np.where(hard, -.25, .25)
        accepted = 2
    assert (np.diff(np.sort(values, axis=1), axis=1) > 0).all()
    rank = values.argsort(axis=1).argsort(axis=1)
    valid = np.where(hard[:, None], rank < accepted, rank >= values.shape[1] - accepted)
    return values, valid, feature, hard


def policy(theta, values, feature):
    logits = (theta[:, 0, None] + theta[:, 1, None] * feature)[:, :, None] * values
    prob = np.exp(logits - logits.max(axis=2, keepdims=True))
    prob /= prob.sum(axis=2, keepdims=True)
    score = values - (prob * values).sum(axis=2, keepdims=True)
    return prob, score


def evaluate(theta, data):
    values, valid, feature, hard = data
    p = (policy(theta, values, feature)[0] * valid).sum(axis=2)
    return {
        "logp": np.log(p).mean(axis=1),
        "pass1": p.mean(axis=1),
        "pass8": (1 - (1 - p) ** 8).mean(axis=1),
        "easy": p[:, ~hard].mean(axis=1),
        "hard": p[:, hard].mean(axis=1),
        "below": (p < .1).mean(axis=1),
    }


def factors(method, n, k):
    """Return A and C for A times mean successful score minus C times mean score."""
    if method == "SERA":
        mixed = ((k > 0) & (k < n)).astype(float)
        return mixed, mixed
    if method in WEIGHTS:
        a = np.array([0., *WEIGHTS[method], 0.])[k]
        return a, a
    alpha = np.zeros(N + 1)
    alpha[N] = 1
    for j in range(N - 1, 0, -1):
        alpha[j] = alpha[j + 1] * (j + GAMMA[method]) / (j + 1)
    return alpha[k], float(method != "Direct10")


def group_updates(method, n, k, success_sum, total_sum):
    a, c = factors(method, n, k)
    return a * (success_sum / np.maximum(k, 1)) - c * (total_sum / np.maximum(n, 1))


def vector_average(group_values, feature):
    return np.stack((group_values.mean(axis=1),
                     (group_values * feature).mean(axis=1)), axis=1)


def sample(method, prob, score, valid, n, uniforms):
    """Generate exactly B*N actions per row, including variable allocations."""
    assert np.all(n.sum(axis=1) == B * N)
    groups = np.repeat(np.arange(n.size), n.ravel())
    cdf = prob.cumsum(axis=2).reshape(n.size, -1)
    answer = (uniforms.reshape(-1, 1) >= cdf[groups, :-1]).sum(axis=1)
    verified = valid[groups % B, answer]
    observed = score.reshape(n.size, -1)[groups, answer]

    def aggregate(v):
        return np.bincount(groups, weights=v, minlength=n.size).reshape(n.shape)

    k = aggregate(verified).astype(int)
    update = group_updates(method, n, k, aggregate(verified * observed), aggregate(observed))
    return update, k


def moments(method, prob, score, valid, n):
    """Per-prompt target, conditional mean and variance along the scalar score.

    Integrate over K and then over the success and failure actions within
    each count. The factor (1,t) is applied after this calculation.
    """
    def conditional(mask):
        mass = prob * mask
        p = mass.sum(axis=2)
        mean = (mass * score).sum(axis=2) / p
        var = (mass * (score - mean[:, :, None]) ** 2).sum(axis=2) / p
        return p[:, :, None], mean[:, :, None], var[:, :, None]

    p, mu, var1 = conditional(valid)
    q, nu, var0 = conditional(~valid)
    n = n[:, :, None]
    k = np.arange(int(n.max()) + 1)
    fail = np.maximum(n - k, 0)
    mass = COMB[n, k] * p ** k * q ** fail
    a, c = factors(method, n, k)
    u = a - c * k / np.maximum(n, 1)
    v = -c * fail / np.maximum(n, 1)
    mean_k = u * mu + v * nu
    var_k = u**2 * var1 / np.maximum(k, 1) + v**2 * var0 / np.maximum(fail, 1)
    mean = (mass * mean_k).sum(axis=2)
    var = (mass * (var_k + (mean_k - mean[:, :, None])**2)).sum(axis=2)
    return p[:, :, 0], mu[:, :, 0], mean, var


def audit(method, prob, score, valid, n, feature, gradient, k):
    p, g, m, var = moments(method, prob, score, valid, n)
    target = vector_average(g, feature)
    expected = vector_average(m, feature)
    trace = (var * (1 + feature ** 2)).sum(axis=1) / B**2
    bias2 = ((expected - target)**2).sum(axis=1)
    return {
        "opposed": ((gradient * target).sum(axis=1) < 0).astype(float),
        "expected_opposed": ((expected * target).sum(axis=1) < 0).astype(float),
        "bias2": bias2,
        "variance": trace,
        "mse": trace + bias2,
        "sample_mse": ((gradient - target)**2).sum(axis=1),
        "train_below": (p < .1).mean(axis=1),
        "all_wrong": ((n > 0) & (k == 0)).mean(axis=1),
        "all_right": ((n > 0) & (k == n)).mean(axis=1),
        "dropped": (n == 0).mean(axis=1),
        "changed": (n != N).mean(axis=1),
        "hard_n": n[:, :4 if prob.shape[-1] == 2 else 8].mean(axis=1),
    }


def train(task, method, rates, seeds, epochs=EPOCHS, diagnostics=False,
          *, radius=8, seed_offset=0):
    """Each rate is evaluated under each seed. No evaluation data enter this function."""
    data = make_data(task, 1, seed_offset)
    data_groups = [tuple(x[i:i+B] for x in data) for i in range(0, len(data[0]), B)]
    rates = np.asarray(rates)
    sources = [rng(seed) for seed in seeds]
    lr = np.repeat(rates, len(seeds))[:, None]
    theta = np.tile([2.1, 0.], (len(lr), 1))
    bound = math.log(9) if task == "A" else radius
    default = np.full((len(lr), B), N)
    successes = np.zeros((len(data_groups), len(lr), B))
    failures = np.zeros_like(successes)
    totals, path = {}, []
    for epoch in range(epochs):
        # Each prompt ID appears once per epoch. Its new counts become
        # available only on its next visit, exactly at the next epoch.
        for j, (values, valid, feature, _) in enumerate(data_groups):
            n = default
            if method == "SERA" and epoch > 0:
                estimate = (.5 + successes[j]) / (1 + successes[j] + failures[j])
                n = sera.choose(estimate)
            uniforms = np.tile(np.stack([r.random(B * N) for r in sources]), (len(rates), 1))
            prob, score = policy(theta, values, feature)
            updates, k = sample(method, prob, score, valid, n, uniforms)
            gradient = vector_average(updates, feature)
            if diagnostics:
                stats = audit(method, prob, score, valid, n, feature, gradient, k)
                for name, value in stats.items():
                    totals[name] = totals.get(name, 0) + value
            theta = np.clip(theta + lr * gradient, -bound, bound)
            path.append(theta)
            if method == "SERA":
                successes[j] = .75 * successes[j] + k
                failures[j] = .75 * failures[j] + n - k
    assert np.all(np.isfinite(theta))
    stats = {name: value / len(path) for name, value in totals.items()}
    return theta, stats, np.array(path)

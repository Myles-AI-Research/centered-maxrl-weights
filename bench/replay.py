"""Recheck endpoints and replay selected trajectories without importing the trainer.

The independent check uses the public finite-table witness file. It regenerates
the data, re-evaluates every test row by sorting, and replays the first rollout
seed for every method and setting, plus the failed Positive run on seed 2020.
"""

import csv
import math
import os
from pathlib import Path
import runpy

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = runpy.run_path(str(ROOT.parent / "finite" / "witnesses.py"))
TABLES = {label: [x / SOURCE["SCALE"] for x in SOURCE["TABLES"][key][0]]
          for label, key in (("V2", "cap_2"), ("V4", "cap_4"),
                             ("Positive", "nonnegative"), ("Signed", "signed"))}
SCALE = 2 / (2 - .9**7)
BETA = 1 / (1 + .9**7 * (6/7)**6 / 1.4)
TABLES.update(MaxRL=[1]*7, Scale=[SCALE]*7, One=[1.89] + [1]*6,
              Joint=[BETA*16/7] + [BETA]*6)
GAMMA = {"CV05": .5, "CV10": 1., "CV15": 1.5, "Direct10": 1.}


def load(path):
    with (ROOT / path).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numbers(task, size, seed):
    source = np.random.default_rng(seed)
    if task == "B":
        return .95 * source.random((size, 8))
    x = .03 * source.random((size, 2))
    x[:, 1] += .97
    keys = source.random((size, 2))
    reverse = keys[:, 0] > keys[:, 1]
    x[reverse] = x[reverse, ::-1]
    return x


def reassess(task, x, row):
    w, u = float(row["w"]), float(row["u"])
    count = 1 if task == "A" else 2
    difficult = np.arange(len(x)) % 32 < 4 * count
    logit = np.full(len(x), w) if task == "A" else w + np.where(difficult, -.25, .25) * u
    weights = np.exp(np.sort(x, axis=1) * logit[:, None])
    mass = np.where(difficult, weights[:, :count].sum(axis=1), weights[:, -count:].sum(axis=1))
    p = mass / weights.sum(axis=1)
    result = dict(logp=np.log(p).mean(), pass1=p.mean(), pass8=1 - ((1-p)**8).mean(),
                  easy=p[~difficult].mean(), hard=p[difficult].mean(), below=(p < .1).mean())
    for key, value in result.items():
        assert abs(value - float(row[key])) < 1e-11, (row, key, value)


def history_count(p):
    """Independent scalar waterline for recorded runs, all prompts active."""
    exposure = [-math.log(1 - q) for q in p]
    lo, hi = 0., 32 * max(exposure)
    for _ in range(70):
        mid = (lo + hi) / 2
        if sum(min(32, max(2, 1 + mid/h)) for h in exposure) <= 256:
            lo = mid
        else:
            hi = mid
    count = [int(min(32, max(2, 1 + lo/h))) for h in exposure]
    order = []
    for j, (q, n) in enumerate(zip(p, count)):
        if n < 32:
            def error(i):
                return (math.exp(-lo) - (1-q)**(i-1))**2
            order.append((error(n+1) - error(n), j))
    for _, j in sorted(order)[:256 - sum(count)]:
        count[j] += 1
    assert sum(count) == 256
    assert all(1-q**n-(1-q)**n >= .05-1e-12 for q, n in zip(p, count))
    return count


def response_weight(label, k, n):
    """Return per-answer multipliers before averaging over n answers."""
    if label in GAMMA:
        g = GAMMA[label]
        b = math.prod((j+g)/j for j in range(k, n)) if k else 0.
        return b, float(label != "Direct10")
    if not 0 < k < n:
        return 0., 0.
    c = 1. if label == "SERA" else TABLES[label][k-1]
    return c*n/k, c


def replay(task, radius, x, row):
    method = row["method"]
    rate = float(row["rate"])
    source = np.random.default_rng(int(row["seed"]))
    wins, total = [0.]*256, [0.]*256
    w, u = 2.1, 0.
    for epoch in range(12):
        for b in range(0, 256, 32):
            counts = [8]*32
            if method == "SERA" and epoch:
                p = [(.5+wins[i]) / (1+total[i]) for i in range(b, b+32)]
                counts = history_count(p)
            dw, du = 0., 0.
            for j, n in enumerate(counts):
                i = b+j
                hard = j < (4 if task == "A" else 8)
                t = 0. if task == "A" else (-.25 if hard else .25)
                q = np.exp((w + t*u)*x[i])
                q /= q.sum()
                answer = np.searchsorted(q.cumsum(), source.random(n))
                picked = x[i, answer]
                limit = 1 if task == "A" else 2
                ordered = sorted(x[i])
                reward = picked <= ordered[limit-1] if hard else picked >= ordered[-limit]
                k = int(reward.sum())
                wins[i] = .75*wins[i] + k
                total[i] = .75*total[i] + n
                pos, base = response_weight(method, k, n)
                change = np.dot(pos*reward - base, picked - np.dot(x[i], q)) / n
                dw += change/32
                du += t*change/32
            w = max(-radius, min(radius, w + rate*dw))
            u = max(-radius, min(radius, u + rate*du))
    observed = float(row["w"]), float(row["u"])
    np.testing.assert_allclose([w, u], observed, atol=1e-10, rtol=0, err_msg=str(row))


def run():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    for dev_path, test_path, offset, goals in [
        ("results/dev.csv", "results/test.csv", 0, ("pass1", "logp")),
        ("sensitivity_results/sensitivity_dev.csv", "sensitivity_results/sensitivity_test.csv",
         10, ("pass1", "logp", "fixed")),
        ("sensitivity_results/sensitivity_dev.csv", "fixed16_results/fixed16.csv",
         10, ("fixed16",)),
    ]:
        dev, test = load(dev_path), load(test_path)
        assert len(dev) == 2*13*13 and len(test) == 2*len(goals)*13*64
        seed = 1000 if offset == 0 else 2000
        replayed = 0
        for case in (("A", "B") if not offset else ("8", "32")):
            field = "task" if not offset else "radius"
            task = case if not offset else "B"
            radius = float(case) if offset else (math.log(9) if case == "A" else 8)
            base = (7100 if task == "A" else 7200) + offset
            train_x = numbers(task, 256, base + 1)
            test_x = numbers(task, 1024, base + 3)
            for method in [*TABLES, "SERA", *GAMMA]:
                grid = [r for r in dev if r[field] == case and r["method"] == method]
                assert len(grid) == 13
                scale = SCALE if method == "Scale" else 1
                for goal in goals:
                    chosen = (2/scale if goal == "fixed" else 16/scale if goal == "fixed16"
                              else float(max(grid, key=lambda r: float(r[goal]))["rate"]))
                    rows = [r for r in test if r[field] == case and r["method"] == method
                            and r["tune"] == goal]
                    assert [int(r["seed"]) for r in rows] == list(range(seed, seed+64))
                    for row in rows:
                        assert abs(float(row["rate"]) - chosen) < 1e-12
                        reassess(task, test_x, row)
                        if (int(row["seed"]) == seed or
                            (method == "Positive" and int(row["seed"]) == 2020 and radius == 32)):
                            replay(task, radius, train_x, row)
                            replayed += 1
        print(f"{test_path} verified {len(test)} endpoints and replayed {replayed} trajectories.")


if __name__ == "__main__":
    run()

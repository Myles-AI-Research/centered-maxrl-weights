"""Rerun from seeds, or recompute the paired report from the supplied records."""

import argparse
import csv
import math
from pathlib import Path
import time

import train as t
import checks
import numpy as np

REFERENCE = Path(__file__).resolve().parent / "results"
DEV = range(100, 116)
TEST = range(1000, 1064)
GOALS = ("logp", "pass1")


def development():
    rows = []
    choices = {}
    for task in "AB":
        dev = t.make_data(task, 2)
        for method in t.METHODS:
            rates = t.RATES / (t.SCALE if method == "Scale" else 1.)
            theta, _, path = t.train(task, method, rates, DEV)
            if method == "MaxRL":
                original = path
            if method == "Scale":
                np.testing.assert_allclose(original, path, rtol=0, atol=1e-10)
            metrics = t.evaluate(theta, dev)
            scores = {name: a.reshape(len(rates), -1).mean(axis=1) for name, a in metrics.items()}
            choices[task, method] = [rates[np.argmax(scores[g])] for g in GOALS]
            for j, rate in enumerate(rates):
                rows.append(dict(task=task, method=method, rate=rate,
                                 **{name: a[j] for name, a in scores.items()}))
            print(f"Development {task} {method:8}  log rate {choices[task, method][0]:.8g}"
                  f"  pass rate {choices[task, method][1]:.8g}", flush=True)
    return rows, choices


def initial_batch(task, method):
    data = t.make_data(task, 1)
    x, z, feature, _ = (v[:t.B] for v in data)
    prob, score = t.policy(np.array([[2.1, 0.]]), x, feature)
    counts = np.full((1, t.B), t.N)
    p, g, m, var = t.moments(method, prob, score, z, counts)
    target = t.vector_average(g, feature)[0]
    expected = t.vector_average(m, feature)[0]
    trace = (var * (1 + feature ** 2)).sum() / t.B**2
    bias2 = np.sum((target - expected)**2)
    return dict(task=task, method=method, target_w=target[0], target_u=target[1],
                mean_w=expected[0], mean_u=expected[1], dot=target @ expected,
                bias2=bias2, variance=trace, mse=bias2 + trace, below=(p < .1).mean())


def heldout(choices):
    rows, initial = [], []
    for task in "AB":
        test = t.make_data(task, 3)
        all_x = np.concatenate([t.make_data(task, s)[0] for s in (1, 2, 3)])
        assert len(np.unique(np.sort(all_x, axis=1), axis=0)) == len(all_x)
        for method in t.METHODS:
            rates = choices[task, method]
            theta, stats, path = t.train(task, method, rates, TEST, diagnostics=True)
            if method == "MaxRL":
                original = path
            if method == "Scale":
                np.testing.assert_allclose(original, path, rtol=0, atol=1e-10)
            metrics = t.evaluate(theta, test)
            init = t.evaluate(np.array([[2.1, 0.]]), test)
            initial.append(dict(**initial_batch(task, method),
                                **{"test_" + k: a[0] for k, a in init.items()}))
            combined = {**metrics, **stats}
            if task == "A":
                assert np.max(combined["train_below"]) == np.max(combined["below"]) == 0
            for group, goal in enumerate(GOALS):
                for j, seed in enumerate(TEST):
                    i = group * len(TEST) + j
                    rows.append(dict(task=task, method=method, tune=goal, rate=rates[group],
                                     seed=seed, w=theta[i, 0], u=theta[i, 1],
                                     **{name: a[i] for name, a in combined.items()}))
            print(f"Retrained {task} {method:8} under both selections.", flush=True)
    return rows, initial


def save(root, datasets):
    root.mkdir(exist_ok=False)
    for name, rows in datasets.items():
        with (root / (name + ".csv")).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def read(name):
    with (REFERENCE / (name + ".csv")).open(encoding="utf-8") as stream:
        return [{k: (v if k in {"task", "method", "tune"} else float(v))
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def compare(datasets):
    for name, actual in datasets.items():
        reference = read(name)
        assert len(actual) == len(reference)
        for i, (row, other) in enumerate(zip(actual, reference)):
            assert row.keys() == other.keys()
            for key, value in row.items():
                want = other[key]
                ok = value == want if isinstance(value, str) else math.isclose(
                    value, want, rel_tol=1e-9, abs_tol=1e-11)
                if not ok:
                    raise ValueError(f"{name} row {i} {key}: got {value}, expected {want}")
        print(f"Verified {name} ({len(actual)} records).")


def paired(rows, task, goal, method, key):
    selected = [r for r in rows if (r["task"], r["tune"], r["method"]) == (task, goal, method)]
    assert [r["seed"] for r in selected] == list(TEST)
    return np.array([r[key] for r in selected])


def report(rows):
    for task in "AB":
        for goal in GOALS:
            print(f"\nTask {task}, tuned for {goal}. Paired {goal} differences against MaxRL.")
            print("method       logp    pass1    pass8     hard    below  opposed      bias2"
                  "   variance        mse       diff         se   W/T/L    worst   leave-one-out")
            base = paired(rows, task, goal, "MaxRL", goal)
            for method in t.METHODS:
                def column(key):
                    return paired(rows, task, goal, method, key)
                mean = [column(key).mean() for key in
                        ("logp", "pass1", "pass8", "hard", "below", "opposed")]
                errors = [column(key).mean() for key in ("bias2", "variance", "mse")]
                delta = column(goal) - base
                wins = np.sum(delta > 1e-12)
                losses = np.sum(delta < -1e-12)
                ties = len(TEST) - wins - losses
                omit = (sum(delta) - delta) / (len(TEST) - 1)
                se = delta.std(ddof=1) / math.sqrt(len(TEST))
                worst = TEST[np.argmin(delta)]
                print(f"{method:8}" + "".join(f" {x:8.5f}" for x in mean) +
                      "".join(f" {x:10.6f}" for x in errors) +
                      f" {delta.mean():10.6f} {se:10.6f} {wins:2}/{ties:2}/{losses:2} {worst:5}"
                      f" [{omit.min():.6f},{omit.max():.6f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path, help="save fresh records in a new directory")
    group.add_argument("--report", action="store_true", help="summarize stored test results only")
    group.add_argument("--dev", action="store_true", help="stop after development")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    if args.report:
        report(read("test"))
        return
    start = time.perf_counter()
    checks.run()
    dev, choices = development()
    if args.dev:
        return
    rows, initial = heldout(choices)
    records = {"dev": dev, "initial": initial, "test": rows}
    if args.save:
        save(args.save, records)
    else:
        compare(records)
    report(rows)
    total = 2 * len(t.METHODS) * (len(t.RATES)*len(DEV) + len(GOALS)*len(TEST))
    print(f"{total} trajectories, {total*t.EPOCHS*t.BATCHES*t.B*t.N} responses.")
    print(f"Total rerun time including checks and reporting: {time.perf_counter()-start:.2f} s.")


if __name__ == "__main__":
    main()

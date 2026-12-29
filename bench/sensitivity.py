"""Post hoc radius sensitivity on fresh prompts and rollout seeds."""

import argparse
from pathlib import Path
import time

import experiment as e
import train as t
import numpy as np

RADII = (8, 32)
DEV = range(200, 216)
TEST = range(2000, 2064)
GOALS = ("logp", "pass1", "fixed")
OFFSET = 10


def run():
    """Finish every development choice before computing any test outcomes."""
    records = {"sensitivity_dev": [], "sensitivity_test": []}
    choices = {}
    dev = t.make_data("B", 2, OFFSET)
    for radius in RADII:
        for method in t.METHODS:
            scale = t.SCALE if method == "Scale" else 1.
            rates = t.RATES / scale
            theta, _, path = t.train("B", method, rates, DEV, radius=radius, seed_offset=OFFSET)
            if method == "MaxRL":
                original = path
            if method == "Scale":
                np.testing.assert_allclose(original, path, rtol=0, atol=1e-10)
            scores = {name: col.reshape(len(rates), -1).mean(axis=1)
                      for name, col in t.evaluate(theta, dev).items()}
            choices[radius, method] = [rates[np.argmax(scores[g])] for g in e.GOALS] + [2 / scale]
            for j, rate in enumerate(rates):
                records["sensitivity_dev"].append(dict(
                    radius=radius, method=method, rate=rate, **{k: v[j] for k, v in scores.items()}))
        print(f"Finished development at radius {radius}.", flush=True)
    test = t.make_data("B", 3, OFFSET)
    all_x = np.concatenate([t.make_data("B", s, offset)[0]
                            for offset in (0, OFFSET) for s in (1, 2, 3)])
    assert len(np.unique(np.sort(all_x, axis=1), axis=0)) == len(all_x)
    for radius in RADII:
        for method in t.METHODS:
            rates = choices[radius, method]
            theta, _, path = t.train("B", method, rates, TEST, radius=radius, seed_offset=OFFSET)
            if method == "MaxRL":
                original = path
            if method == "Scale":
                np.testing.assert_allclose(original, path, rtol=0, atol=1e-10)
            scores = t.evaluate(theta, test)
            walls = np.mean(np.abs(path) == radius, axis=0)
            for j, goal in enumerate(GOALS):
                for k, seed in enumerate(TEST):
                    i = j * len(TEST) + k
                    records["sensitivity_test"].append(dict(
                        radius=radius, method=method, tune=goal, rate=rates[j], seed=seed,
                        w=theta[i, 0], u=theta[i, 1], wall_w=walls[i, 0], wall_u=walls[i, 1],
                        **{name: v[i] for name, v in scores.items()}))
        print(f"Finished test at radius {radius}.", flush=True)
    return records


def report(rows):
    for goal in GOALS:
        print(f"\nSelection {goal}. Each tuple shows log p, pass@1, hard pass@1, and"
              " the fraction of steps at the instruction boundary.")
        print("         |              radius 8                  |             radius 32")
        for method in t.METHODS:
            out = []
            for radius in RADII:
                subset = [r for r in rows if (r["method"], r["tune"], r["radius"])
                          == (method, goal, radius)]
                assert [r["seed"] for r in subset] == list(TEST)
                out.append(" ".join(f"{np.mean([r[k] for r in subset]):8.5f}"
                                    for k in ("logp", "pass1", "hard", "wall_u")))
            print(f"{method:8} | {out[0]}  | {out[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path, help="write a new record directory")
    group.add_argument("--report", action="store_true", help="print stored results only")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    e.REFERENCE = Path(__file__).resolve().parent / "sensitivity_results"
    if args.report:
        report(e.read("sensitivity_test"))
        return
    start = time.perf_counter()
    records = run()
    if args.save:
        e.save(args.save, records)
    else:
        e.compare(records)
    report(records["sensitivity_test"])
    total = len(RADII)*len(t.METHODS)*(len(t.RATES)*len(DEV) + len(GOALS)*len(TEST))
    print(f"{total} trajectories, {total*t.EPOCHS*t.BATCHES*t.B*t.N} responses.")
    print(f"Total sensitivity time including reporting: {time.perf_counter()-start:.2f} s.")


if __name__ == "__main__":
    main()

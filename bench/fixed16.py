"""Post hoc matched-rate control for the radius comparison."""

import argparse
from pathlib import Path

import experiment as e
import sensitivity as s
import train as t
import numpy as np


def run():
    records = []
    test = t.make_data("B", 3, s.OFFSET)
    for radius in s.RADII:
        for method in t.METHODS:
            eta = 16 / (t.SCALE if method == "Scale" else 1.)
            theta, _, path = t.train("B", method, [eta], s.TEST, radius=radius, seed_offset=s.OFFSET)
            if method == "MaxRL":
                original = path
            if method == "Scale":
                np.testing.assert_allclose(original, path, rtol=0, atol=1e-10)
            scores = t.evaluate(theta, test)
            walls = np.mean(np.abs(path) == radius, axis=0)
            for i, seed in enumerate(s.TEST):
                records.append(dict(
                    radius=radius, method=method, tune="fixed16", rate=eta, seed=seed,
                    w=theta[i, 0], u=theta[i, 1], wall_w=walls[i, 0], wall_u=walls[i, 1],
                    **{name: v[i] for name, v in scores.items()}))
    return records


def report(fixed, tuned):
    def column(rows, radius, method, goal, metric):
        selected = [r for r in rows if (r["radius"], r["method"], r["tune"])
                    == (radius, method, goal)]
        assert [r["seed"] for r in selected] == list(s.TEST)
        return np.array([r[metric] for r in selected])
    for radius in s.RADII:
        for goal, records in (("pass1", tuned), ("fixed", tuned), ("fixed16", fixed)):
            print(f"Radius {radius}, {goal}. Paired pass@1 vs MaxRL.")
            base = column(records, radius, "MaxRL", goal, "pass1")
            print("Method      rate    pass1      hard       diff        se W/T/L    worst")
            for method in t.METHODS:
                rate = column(records, radius, method, goal, "rate")
                score = column(records, radius, method, goal, "pass1")
                hard = column(records, radius, method, goal, "hard")
                d = score - base
                w, l = (d > 1e-12).sum(), (d < -1e-12).sum()
                se = d.std(ddof=1) / np.sqrt(len(d))
                print(f"{method:8} {rate[0]:7.3f} {score.mean():9.6f} {hard.mean():9.6f}"
                      f" {d.mean():10.6f} {se:9.6f} {w:2}/{len(d)-w-l:2}/{l:2} {s.TEST[d.argmin()]}")
                if goal == "pass1":
                    fixed_rate = column(fixed, radius, method, "fixed16", "rate")
                    if np.array_equal(rate, fixed_rate):
                        np.testing.assert_allclose(score, column(fixed, radius, method, "fixed16",
                                                                 "pass1"), rtol=0, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path, help="write a new record directory")
    group.add_argument("--report", action="store_true", help="print stored results only")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    root = Path(__file__).resolve().parent
    e.REFERENCE = root / "sensitivity_results"
    tuned = e.read("sensitivity_test")
    e.REFERENCE = root / "fixed16_results"
    if args.report:
        records = e.read("fixed16")
    else:
        records = run()
        if args.save:
            e.save(args.save, {"fixed16": records})
        else:
            e.compare({"fixed16": records})
    report(records, tuned)


if __name__ == "__main__":
    main()

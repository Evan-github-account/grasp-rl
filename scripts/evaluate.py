"""Recomputes the results of the README from results/final_test.npz.

Per set (household, construction, unseen) and method (random, before, after): y = reward, q = predicted value, kind, id = (pile, object).
"""
import csv
from pathlib import Path

import numpy as np


def main():
    z = np.load(Path(__file__).resolve().parents[1] / "results/final_test.npz")
    rng, both = np.random.default_rng(0), []
    print("set            random  before   after   change (95 % interval, resampled by pile)   picks   Brier before / after")
    for n in ("household", "construction", "unseen", "all"):
        if n == "all":
            y = {w: np.concatenate([b[w] for b in both]) for w in ("random", "before", "after")}
            q = {w: np.concatenate([b["q" + w] for b in both]) for w in ("before", "after")}
            pile = np.concatenate([b["pile"] for b in both])
        else:
            y = {w: z[f"{n}/{w}/y"] for w in ("random", "before", "after")}
            q = {w: z[f"{n}/{w}/q"] for w in ("before", "after")}
            assert all((z[f"{n}/before/id"] == z[f"{n}/{w}/id"]).all() for w in ("random", "after"))
            pile = z[f"{n}/before/id"][:, 0]
            both.append(dict(y, pile=pile, **{"q" + w: v for w, v in q.items()}))
        d, (_, k) = y["after"] - y["before"], np.unique(pile, return_inverse=True)
        s, c = np.bincount(k, d), np.bincount(k)
        i = rng.integers(0, len(s), (4000, len(s)))
        lo, hi = np.quantile(s[i].sum(1) / c[i].sum(1), (.025, .975))
        print(f"{n:<13} {100 * y['random'].mean():6.1f}  {100 * y['before'].mean():6.1f}  {100 * y['after'].mean():6.1f}   {100 * d.mean():+5.1f}  ({100 * lo:+.1f} to {100 * hi:+.1f})"
              f"{len(d):32d}   {((q['before'] - y['before']) ** 2).mean():.3f} / {((q['after'] - y['after']) ** 2).mean():.3f}")
    print("\nobjects with the lowest success after learning (at least 30 picks): before -> after")
    k = np.concatenate([z[f"{n}/after/kind"] for n in ("household", "construction", "unseen")])
    a, b = (np.concatenate([z[f"{n}/{w}/y"] for n in ("household", "construction", "unseen")]) for w in ("after", "before"))
    for s, m in sorted((a[k == m].mean(), m) for m in np.unique(k) if (k == m).sum() >= 30)[:6]:
        print(f"  {m:<16} {100 * b[k == m].mean():5.1f} -> {100 * s:5.1f}   of {(k == m).sum()}")

    print("\nmoving conveyor: successful picks before / after learning")
    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/conveyor_test.csv")))
    for n in ("household", "construction", "unseen", ""):
        k = [[x["result"] == "ok" for x in r if x["weights"] == w and n in ("", x["group"])] for w in ("before", "after")]
        print(f"  {n or 'all':<13} " + "  /  ".join(f"{sum(v)} of {len(v)} ({100 * sum(v) / len(v):.1f} %)" for v in k))

    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/stacking_test.csv")))
    print("\nobjects below another one, found by geometry / model (true: carries more than 20 % of the weight of another object)")
    for n in ("household", "construction", "unseen", "all"):
        k = [x for x in r if n in (x["objects"], "all")]
        y = np.array([float(x["carried_share_of_weight"]) > .2 for x in k])
        p = [np.array([x[m] == "1" for x in k]) for m in ("geometry_below", "model_below")]
        print(f"  {n:<13} found " + " / ".join(f"{(q & y).sum()} of {y.sum()}" for q in p) + "   false alarms " + " / ".join(f"{(q & ~y).sum()} of {(~y).sum()}" for q in p))


if __name__ == "__main__":
    main()

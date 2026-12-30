"""Recomputes the results of the README from results/.

new_piles_test.csv: versions 1.0.0 and 1.1.0 on the same 1,600 piles. final_test.npz: effect of the first stage of learning.

Per set (household, construction, unseen) and method (random, before, after): y = reward, q = predicted value, kind, id = (pile, object).
"""
import csv
from pathlib import Path

import numpy as np


def new_piles():
    r = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/new_piles_test.csv")))
    get = lambda k, t=str: np.array([t(x[k]) for x in r])
    v, n, y, q, clear, pile = get("version"), get("set"), get("success", int), get("value", float), get("clear") == "1", np.char.add(get("set"), get("pile"))
    print("new piles, success of version 1.0.0 / 1.1.0")
    for name, k in [(m, n == m) for m in dict.fromkeys(n)] + [("all", n != ""), ("clear objects", clear)]:
        print(f"  {name:<14}" + " / ".join(f"{100 * y[k & (v == w)].mean():5.1f} % of {(k & (v == w)).sum()}" for w in ("1.0.0", "1.1.0")))
    _, i = np.unique(pile, return_inverse=True)
    S = [(np.bincount(i, y * (v == w)), np.bincount(i, v == w)) for w in ("1.0.0", "1.1.0")]
    rng, d = np.random.default_rng(0), []
    for _ in range(4000):
        j = rng.integers(0, i.max() + 1, i.max() + 1)
        d.append(S[1][0][j].sum() / S[1][1][j].sum() - S[0][0][j].sum() / S[0][1][j].sum())
    lo, hi = 100 * np.quantile(d, (.025, .975))
    print(f"  change of all: 95 % interval {lo:+.1f} to {hi:+.1f} points; Brier score " + " / ".join(f"{((q - y)[v == w] ** 2).mean():.3f}" for w in ("1.0.0", "1.1.0")) + "\n")


def main():
    new_piles()
    print("first stage of learning, gripper alone")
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


if __name__ == "__main__":
    main()

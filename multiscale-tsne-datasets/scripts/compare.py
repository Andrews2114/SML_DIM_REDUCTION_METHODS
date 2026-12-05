"""Full comparison: single perplexities vs multiscale mixtures, over several seeds.

Singles:  perplexities 10, 30, 100, 200.
Mixtures: {10,100} 1/2-1/2, {10,100} 1/4-3/4, {30,200} 1/2-1/2, {5,15,50,150} equal.
For each method: mean raw L and G over seeds; then L and G rescaled to the singles' range,
  L' = (L - min_singles L) / (max_singles L - min_singles L)   (same for G),
score = min(L', G'), gain = score - best single score.

Usage: python scripts/compare.py tiny_n8_off3.0 [more datasets ...] [--seeds 5] [--out results]
Writes results/<dataset>_compare.csv and prints a table.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.io import load
from mstsne import joint_affinities, mixture_affinities, embed, score

SINGLES = [10, 30, 100, 200]
MIXTURES = {
    "mix{10,100} 1/2-1/2": ([10, 100], [0.5, 0.5]),
    "mix{10,100} 1/4-3/4": ([10, 100], [0.25, 0.75]),
    "mix{30,200} 1/2-1/2": ([30, 200], [0.5, 0.5]),
    "mix{5,15,50,150} eq": ([5, 15, 50, 150], None),
}


def run(name, seeds, backend):
    X, meta = load(name)
    rows = []
    methods = [("perp%d" % p, "single", lambda s, p=p: joint_affinities(X, p, seed=s, backend=backend)) for p in SINGLES]
    methods += [(m, "mixture", lambda s, pw=pw: mixture_affinities(X, pw[0], pw[1], seed=s, backend=backend))
                for m, pw in MIXTURES.items()]
    for m, kind, affs in methods:
        P = affs(0)                      # affinities are deterministic (exact kNN); only the init varies
        for s in range(seeds):
            Y = embed(P, seed=s, backend=backend)
            L, G = score(name, Y, X, meta)
            rows.append(dict(dataset=name, method=m, kind=kind, seed=s, L=L, G=G))
            print("  %-22s seed %d  L=%.3f G=%.3f" % (m, s, L, G), flush=True)
    return pd.DataFrame(rows)


def summarise(df):
    t = df.groupby(["method", "kind"], sort=False)[["L", "G"]].agg(["mean", "std"])
    t.columns = ["L", "L_sd", "G", "G_sd"]
    t = t.reset_index()
    s = t[t.kind == "single"]
    for c in ("L", "G"):
        lo, hi = s[c].min(), s[c].max()
        t[c + "_rescaled"] = (t[c] - lo) / (hi - lo) if hi > lo else np.nan
    t["score"] = t[["L_rescaled", "G_rescaled"]].min(axis=1)
    t["gain"] = t["score"] - t.loc[t.kind == "single", "score"].max()
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--backend", choices=["opentsne", "numpy"], default="opentsne")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 200); pd.set_option("display.precision", 3)
    for name in a.datasets:
        t0 = time.time(); print(name, flush=True)
        df = run(name, a.seeds, a.backend)
        df.to_csv(os.path.join(a.out, name + "_runs.csv"), index=False)
        t = summarise(df)
        t.to_csv(os.path.join(a.out, name + "_compare.csv"), index=False)
        print(t.to_string(index=False)); print("(%.0f s)\n" % (time.time() - t0))


if __name__ == "__main__":
    main()

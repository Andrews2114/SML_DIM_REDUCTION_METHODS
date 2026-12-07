"""Tune single-perplexity and multiscale t-SNE on every dataset and keep all the L/G scores.

Grid
  single:     perplexity K in {5, 10, 20, 30, 50, 100, 200, 300}
  multiscale: P_alpha = alpha * P_s + (1 - alpha) * P_l,
              K_s in {5, 10, 30}, K_l in {100, 300}, alpha in {0.1, 0.25, 0.5, 0.75, 0.9}
Each configuration is embedded with several seeds (random init; the affinities are deterministic).

Wide grid (--grid wide, used for Paul15 with --seeds 15):
  single:     K in {5, 7, 10, 12, 15, 20, 30, 50, 100, 200, 300, 500}
  multiscale: K_s in {3, 5, 10}, K_l in {200, 300, 500}, alpha in {0.6, 0.7, 0.75, 0.8, 0.85, 0.9}

Selection (same rule as scripts/compare.py, applied per dataset):
  L' = (L - min_singles L) / (max_singles L - min_singles L), same for G (means over seeds),
  score = min(L', G'); the best single and the best multiscale are the ones with the highest score.

Besides score, the summary has frontier_gain for each multiscale configuration: the smallest, over all
single perplexities K, of max(L - L_K, G - G_K). It is positive exactly when no single perplexity is at
least as good on both L and G ("up and right" of the single-K curve), and it is in units of L and G.

Usage (from the repository root):
  python scripts/tune.py --seeds 5                                # all five datasets, default grid
  python scripts/tune.py paul15 --grid wide --seeds 15 --merge    # replace Paul15 by the wide grid
Writes results/tuning_runs.csv (one row per run), results/tuning_summary.csv (one row per
configuration) and results/best_configs.json.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.io import load
from mstsne import joint_affinities, embed, score

DATASETS = ["tiny_n8_off3.0", "tiny_n5_off2.5", "coil_digits", "paul15", "bonemarrow_sub3000_seed0"]
SINGLES = [5, 10, 20, 30, 50, 100, 200, 300]
K_SMALL, K_LARGE = [5, 10, 30], [100, 300]
ALPHAS = [0.1, 0.25, 0.5, 0.75, 0.9]
WIDE = dict(singles=[5, 7, 10, 12, 15, 20, 30, 50, 100, 200, 300, 500], k_small=[3, 5, 10],
            k_large=[200, 300, 500], alphas=[0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
DEFAULT = dict(singles=SINGLES, k_small=K_SMALL, k_large=K_LARGE, alphas=ALPHAS)


def configs(grid=DEFAULT):
    for k in grid["singles"]:
        yield dict(kind="single", K=k, K_s=np.nan, K_l=np.nan, alpha=np.nan)
    for ks in grid["k_small"]:
        for kl in grid["k_large"]:
            for a in grid["alphas"]:
                yield dict(kind="multiscale", K=np.nan, K_s=ks, K_l=kl, alpha=a)


def label(c):
    if c["kind"] == "single":
        return "K=%d" % c["K"]
    return "Ks=%d,Kl=%d,a=%g" % (c["K_s"], c["K_l"], c["alpha"])


def run(name, seeds, grid=DEFAULT):
    X, meta = load(name)
    cache = {}
    def P_of(k):                                  # joint affinities, cached per perplexity
        if k not in cache:
            cache[k] = joint_affinities(X, min(k, (len(X) - 1) / 3.0))
        return cache[k]
    rows = []
    for c in configs(grid):
        P = P_of(c["K"]) if c["kind"] == "single" else c["alpha"] * P_of(c["K_s"]) + (1 - c["alpha"]) * P_of(c["K_l"])
        for s in range(seeds):
            L, G = score(name, embed(P, seed=s), X, meta)
            rows.append(dict(dataset=name, config=label(c), seed=s, L=L, G=G, **c))
        print("  %-22s L=%.3f G=%.3f" % (label(c), np.mean([r["L"] for r in rows[-seeds:]]),
                                         np.mean([r["G"] for r in rows[-seeds:]])), flush=True)
    return pd.DataFrame(rows)


def summarise(df):
    keys = ["dataset", "config", "kind", "K", "K_s", "K_l", "alpha"]
    t = df.groupby(keys, sort=False, dropna=False)[["L", "G"]].agg(["mean", "std"])
    t.columns = ["L", "L_sd", "G", "G_sd"]
    t = t.reset_index()
    out = []
    for _, d in t.groupby("dataset", sort=False):
        d = d.copy(); s = d[d.kind == "single"]
        for c in ("L", "G"):
            lo, hi = s[c].min(), s[c].max()
            d[c + "_rescaled"] = (d[c] - lo) / (hi - lo) if hi > lo else np.nan
        d["score"] = d[["L_rescaled", "G_rescaled"]].min(axis=1)
        sL, sG = s["L"].values, s["G"].values
        d["frontier_gain"] = [np.min(np.maximum(l - sL, g - sG)) if k == "multiscale" else np.nan
                              for k, l, g in zip(d.kind, d.L, d.G)]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def best_configs(t, n_seeds):
    best = {}
    for name, d in t.groupby("dataset", sort=False):
        best[name] = {}
        for kind in ("single", "multiscale"):
            r = d[d.kind == kind].sort_values("score", ascending=False).iloc[0]
            best[name][kind] = {k: (None if pd.isna(r[k]) else float(r[k]))
                                for k in ("K", "K_s", "K_l", "alpha", "L", "G", "L_sd", "G_sd", "score", "frontier_gain")}
            best[name][kind]["n_seeds"] = int(n_seeds[name])
            best[name][kind]["config"] = r["config"]
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--grid", choices=["default", "wide"], default="default")
    ap.add_argument("--merge", action="store_true",
                    help="keep the other datasets already in results/tuning_runs.csv, replace only these")
    a = ap.parse_args()
    grid = WIDE if a.grid == "wide" else DEFAULT
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for name in a.datasets:
        t0 = time.time(); print(name, flush=True)
        runs.append(run(name, a.seeds, grid))
        print("  (%.0f s)" % (time.time() - t0), flush=True)
    df = pd.concat(runs, ignore_index=True)
    old = os.path.join(a.out, "tuning_runs.csv")
    if a.merge and os.path.exists(old):
        prev = pd.read_csv(old)
        prev = prev[~prev.dataset.isin(a.datasets)]
        order = [d for d in DATASETS if d in set(prev.dataset) | set(a.datasets)]
        df = pd.concat([prev, df], ignore_index=True)
        df["_o"] = df.dataset.map({d: i for i, d in enumerate(order)})
        df = df.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)
    df.to_csv(os.path.join(a.out, "tuning_runs.csv"), index=False)
    t = summarise(df)
    t.to_csv(os.path.join(a.out, "tuning_summary.csv"), index=False, float_format="%.4f")
    best = best_configs(t, df.groupby("dataset").seed.nunique())
    with open(os.path.join(a.out, "best_configs.json"), "w") as f:
        json.dump(best, f, indent=2)
    for name, b in best.items():
        print("%-26s single %-10s L=%.3f G=%.3f | multiscale %-20s L=%.3f G=%.3f" % (
            name, b["single"]["config"], b["single"]["L"], b["single"]["G"],
            b["multiscale"]["config"], b["multiscale"]["L"], b["multiscale"]["G"]))


if __name__ == "__main__":
    main()

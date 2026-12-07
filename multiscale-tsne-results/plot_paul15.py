"""Paul15 embeddings for the conclusion slide: best single perplexity vs best multiscale t-SNE.

Reads the selected configurations from results/best_configs.json (scripts/tune.py) and, for each, the
seed whose (L, G) is closest to that configuration's mean over seeds (a representative run, not the
luckiest one). The multiscale map is rotated/reflected onto the single-scale map (orthogonal
Procrustes) so the two are drawn in the same orientation; this changes nothing in the embedding.

Writes, in --fig (each as .pdf and .png):
  paul15_side_by_side            both maps, coloured by cell type (Paul et al. clusters)
  paul15_single                  single-scale map alone
  paul15_multiscale              multiscale map alone
  paul15_side_by_side_pseudotime both maps coloured by DPT pseudotime (alternative)
and results/paul15_embeddings.npz (Y_single, Y_multiscale, labels, configs, scores).

By default (--select nondominated) the multiscale map is, among the configurations that no single K
beats on both L and G (frontier_gain > 0, see scripts/tune.py), the one with the best min(L', G').
--select score ignores the frontier condition, --select frontier takes the largest frontier_gain, and
--multiscale "Ks=5,Kl=300,a=0.75" forces one configuration of the grid.

Usage: python scripts/plot_paul15.py [--res results] [--fig figures] [--seed N] [--no-labels]
                                     [--select nondominated|score|frontier] [--multiscale CONFIG]
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import style
from style import plt, INK, MUTED
from datasets.io import load
from mstsne import joint_affinities, embed, score

NAME = "paul15"
# Colour by lineage: erythroid in oranges (MEP light -> Ery dark), myeloid in blues, the rest distinct.
COLORS = {
    "7MEP": "#F3C08F", "6Ery": "#EDA266", "5Ery": "#E3843F", "4Ery": "#D2722E", "3Ery": "#B85A1E",
    "2Ery": "#97461A", "1Ery": "#6E3313",
    "9GMP": "#A9BCE6", "10GMP": "#7F9AD8", "14Mo": "#4D6EC0", "15Mo": "#2F4B9A",
    "16Neu": "#2A9D8F", "17Neu": "#1D6E66",
    "8Mk": "#8E5BA6", "12Baso": "#9AB14A", "13Baso": "#6B8E23", "18Eos": "#C9A227",
    "11DC": "#C75B8F", "19Lymph": "#7A7A7A",
}
GROUPS = [  # (text label on the map, clusters)
    ("MEP", ["7MEP"]), ("Ery", ["1Ery", "2Ery", "3Ery", "4Ery", "5Ery", "6Ery"]),
    ("GMP", ["9GMP", "10GMP"]), ("Mo", ["14Mo", "15Mo"]), ("Neu", ["16Neu", "17Neu"]),
    ("Mk", ["8Mk"]), ("Baso", ["12Baso", "13Baso"]), ("DC", ["11DC"]), ("Lymph", ["19Lymph"]),
]
LEGEND = [("erythroid (MEP to Ery)", "#D2722E"), ("GMP", "#7F9AD8"), ("monocytes", "#4D6EC0"),
          ("neutrophils", "#2A9D8F"), ("megakaryocytes", "#8E5BA6"), ("basophils", "#6B8E23"),
          ("eosinophils", "#C9A227"), ("dendritic", "#C75B8F"), ("lymphoid", "#7A7A7A")]


def representative_seed(runs, config):
    r = runs[(runs.dataset == NAME) & (runs.config == config)]
    d = (r.L - r.L.mean()) ** 2 + (r.G - r.G.mean()) ** 2
    return int(r.loc[d.idxmin(), "seed"])


def title(kind, b):
    if kind == "single":
        return "single-scale t-SNE  ($K = %d$)" % b["K"]
    a = b["alpha"]
    a = {0.5: "1/2", 0.25: "1/4", 0.75: "3/4"}.get(a, "%g" % a)
    return "multiscale t-SNE  ($K_s = %d,\\ K_\\ell = %d,\\ \\alpha = %s$)" % (b["K_s"], b["K_l"], a)


def draw(ax, Y, meta, head, sub, labels=True, color_by="label"):
    lab = meta["label"]
    if color_by == "label":
        order = np.random.RandomState(0).permutation(len(Y))   # no cluster systematically on top
        ax.scatter(Y[order, 0], Y[order, 1], c=[COLORS[l] for l in lab[order]], s=3.5, lw=0, rasterized=True)
    else:
        pt = meta["pseudotime"]
        sc = ax.scatter(Y[:, 0], Y[:, 1], c=pt, cmap="cividis", vmax=np.percentile(pt[np.isfinite(pt)], 99), s=3.5, lw=0, rasterized=True)
    if labels:
        for text, cl in GROUPS:
            m = np.isin(lab, cl)
            p = np.median(Y[m], axis=0)
            ax.text(p[0], p[1], text, fontsize=8.5, ha="center", va="center", color=INK,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#9A9A9A"); s.set_linewidth(0.8)
    lo, hi = Y.min(0), Y.max(0); pad = 0.04 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal", adjustable="box"); ax.set_anchor("N")
    ax.set_title(head, fontsize=11, loc="left", pad=16)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    return None if color_by == "label" else sc


def legend(fig, axes, ncol):
    fig.canvas.draw()                      # the boxes shrink to the data's aspect: put the legend under them
    y = min(ax.get_position().y0 for ax in np.atleast_1d(axes)) - 0.02
    h = [Line2D([], [], marker="o", ls="", color=c, ms=6) for _, c in LEGEND]
    fig.legend(h, [t for t, _ in LEGEND], loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y),
               fontsize=9, handletextpad=0.2, columnspacing=1.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results")
    ap.add_argument("--fig", default="figures")
    ap.add_argument("--seed", type=int, help="use this seed for both maps instead of the representative ones")
    ap.add_argument("--no-labels", action="store_true", help="no cell-type names on the maps")
    ap.add_argument("--select", choices=["nondominated", "score", "frontier"], default="nondominated")
    ap.add_argument("--multiscale", help='a configuration name from the grid, e.g. "Ks=5,Kl=300,a=0.75"')
    ap.add_argument("--from-npz", action="store_true",
                    help="redraw from results/paul15_embeddings.npz (no t-SNE run; restyling only)")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    style.setup()
    best = json.load(open(os.path.join(a.res, "best_configs.json")))[NAME]
    allsum = pd.read_csv(os.path.join(a.res, "tuning_summary.csv"))
    allsum = allsum[allsum.dataset == NAME]
    summ = allsum[allsum.kind == "multiscale"]
    z = np.load(os.path.join(a.res, "paul15_embeddings.npz")) if a.from_npz else None
    if z is not None:
        r = summ[summ.config == str(z["config_multiscale"])].iloc[0]
    elif a.multiscale:
        r = summ[summ.config == a.multiscale].iloc[0]
    elif a.select == "frontier":
        r = summ.sort_values("frontier_gain", ascending=False).iloc[0]
    else:
        cand = summ[summ.frontier_gain > 0] if a.select == "nondominated" and (summ.frontier_gain > 0).any() else summ
        r = cand.sort_values("score", ascending=False).iloc[0]
    best["multiscale"] = dict(config=r.config, K_s=r.K_s, K_l=r.K_l, alpha=r.alpha)
    runs = pd.read_csv(os.path.join(a.res, "tuning_runs.csv"))
    X, meta = load(NAME)

    Y, sc_, seeds = {}, {}, {}
    for kind in (() if z is not None else ("single", "multiscale")):
        b = best[kind]
        if kind == "single":
            P = joint_affinities(X, b["K"])
        else:
            P = b["alpha"] * joint_affinities(X, b["K_s"]) + (1 - b["alpha"]) * joint_affinities(X, b["K_l"])
        seeds[kind] = a.seed if a.seed is not None else representative_seed(runs, b["config"])
        Y[kind] = embed(P, seed=seeds[kind])
        sc_[kind] = score(NAME, Y[kind], X, meta)
        print("%-10s %-22s seed %d  L=%.3f G=%.3f" % (kind, b["config"], seeds[kind], *sc_[kind]))

    if z is not None:                        # saved maps are already aligned
        Y = {"single": z["Y_single"], "multiscale": z["Y_multiscale"]}
        seeds = {"single": int(z["seed_single"]), "multiscale": int(z["seed_multiscale"])}
        sc_ = {"single": tuple(z["LG_single"]), "multiscale": tuple(z["LG_multiscale"])}
    else:
        # align the multiscale map to the single-scale one (rotation/reflection + uniform scale)
        A = Y["single"] - Y["single"].mean(0); B = Y["multiscale"] - Y["multiscale"].mean(0)
        R, _ = orthogonal_procrustes(B, A)
        Y["multiscale"] = B @ R * (np.linalg.norm(A) / np.linalg.norm(B))
        Y["single"] = A

    # captions give the mean over all seeds (as in the tables); the map itself is one representative seed
    n_seeds = runs[runs.dataset == NAME].seed.nunique()
    mean = {k: tuple(allsum.loc[allsum.config == best[k]["config"], ["L", "G"]].iloc[0]) for k in Y}
    sub = {k: "$L = %.3f$  (local: pseudotime order)    $G = %.3f$  (global: cluster layout)    mean of %d seeds"
              % (mean[k] + (n_seeds,)) for k in Y}
    heads = {k: title(k, best[k]) for k in Y}
    lab = not a.no_labels

    # Fixed page size (855 x 396 pt) and fixed legend position, so that LaTeX trims such as
    # \includegraphics[trim=214 8 205 356, clip]{paul15_side_by_side.pdf} (legend only) keep working.
    W, H = 855.0, 396.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    axes = [fig.add_axes([x / W, 52 / H, 410 / W, (H - 52 - 40) / H]) for x in (10, 435)]
    for ax, k in zip(axes, ("single", "multiscale")):
        draw(ax, Y[k], meta, heads[k], sub[k], lab)
    h = [Line2D([], [], marker="o", ls="", color=c, ms=6) for _, c in LEGEND]
    fig.legend(h, [t for t, _ in LEGEND], loc="lower center", ncol=5, bbox_to_anchor=(0.505, 6 / H),
               fontsize=9, handletextpad=0.2, columnspacing=1.2, borderpad=0.2)
    style.save(fig, os.path.join(a.fig, "paul15_side_by_side"), tight=False); plt.close(fig)

    for k in ("single", "multiscale"):
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        draw(ax, Y[k], meta, heads[k], "$L = %.3f$ (local)    $G = %.3f$ (global)    mean of %d seeds" % (mean[k] + (n_seeds,)), lab)
        fig.tight_layout(rect=(0, 0.12, 1, 1)); legend(fig, ax, 3)
        style.save(fig, os.path.join(a.fig, "paul15_" + k)); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, k in zip(axes, ("single", "multiscale")):
        s = draw(ax, Y[k], meta, heads[k], sub[k], lab, color_by="pseudotime")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.canvas.draw()
    y0 = min(ax.get_position().y0 for ax in axes)
    cax = fig.add_axes([0.38, y0 - 0.06, 0.24, 0.022])
    cb = fig.colorbar(s, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
    cb.set_label("DPT pseudotime", fontsize=9); cb.ax.tick_params(labelsize=8)
    style.save(fig, os.path.join(a.fig, "paul15_side_by_side_pseudotime")); plt.close(fig)

    np.savez(os.path.join(a.res, "paul15_embeddings.npz"), Y_single=Y["single"], Y_multiscale=Y["multiscale"],
             label=meta["label"], pseudotime=meta["pseudotime"],
             config_single=best["single"]["config"], config_multiscale=best["multiscale"]["config"],
             seed_single=seeds["single"], seed_multiscale=seeds["multiscale"],
             LG_single=np.array(sc_["single"]), LG_multiscale=np.array(sc_["multiscale"]))


if __name__ == "__main__":
    main()

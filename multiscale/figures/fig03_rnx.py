"""Fig. 03a — neighbourhood preservation at every scale: R_NX(k) curves.

Maps (cached embeddings, same data as fig01/fig02): t-SNE at K = 10 and K = 300
(fig01) and multiscale t-SNE with alpha = 1/4, 1/2, 3/4 (fig02), seeds 0-4 each.
R_NX(k) (Lee & Verleysen) via the co-ranking matrix; AUC on a log-k scale.
The slide plot shows K = 10, K = 300 and alpha = 1/2 (mean over seeds, min-max band).

Run from the repository root:
    python -m multiscale.figures.fig03_rnx
    python -m multiscale.figures.fig03_rnx --plot-only    # redraw from out/fig03_metrics.json
"""

import json
import sys
from pathlib import Path

import numpy as np

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import fig01_perplexity_dilemma as f1
from multiscale.figures import fig02_multiscale as f2
from multiscale.figures.fig01_perplexity_dilemma import _save_json
from multiscale.figures.style import MUTED, meaningful_grid, plt, save
from multiscale.metrics import rank_matrix, rnx_curve

OUT = Path(__file__).resolve().parent / "out"
METRICS_FILE = OUT / "fig03_metrics.json"
SEEDS = [0, 1, 2, 3, 4]
DATA_SEED = 0

# map key -> (description, alpha = weight on the small scale)
MAPS = {"K10": ("t-SNE, K = 10", 1.0),
        "K300": ("t-SNE, K = 300", 0.0),
        "alpha0.25": ("multiscale, alpha = 1/4", 0.25),
        "alpha0.5": ("multiscale, alpha = 1/2", 0.5),
        "alpha0.75": ("multiscale, alpha = 3/4", 0.75)}
SLIDE_MAPS = ["K10", "K300", "alpha0.5"]
# line styles as in the fig02 sketch (no A/B colours)
# legend entries are two lines (name, AUC); label: slide names, short: report-panel names
LINE = {"K10": dict(color="#4a4a4a", ls=(0, (4, 2.2)), label="small perplexity (K = 10)", short="K = 10"),
        "K300": dict(color="#a3a3a3", ls=(0, (1, 1.6)), label="large perplexity (K = 300)", short="K = 300"),
        "alpha0.5": dict(color="black", ls="-", label=r"multiscale ($\alpha$ = 1/2)",
                         short=r"$\alpha$ = 1/2")}
# group sizes of the data (tiny group incl. the point itself, subcluster, parent group A/B)
REF_K = [(8, "tiny group"), (150, "subcluster"), (466, "group A/B")]
SHORTFALL_TOL = 0.05
BAND_ALPHA = 0.12
BAND_K_MAX = 800
LEGEND_K = 10            # left edge of the legend, in k


# --------------------------------------------------------------------------- #
def load_maps():
    """{map key: [Y for seeds 0-4]} from the fig01/fig02 caches; computes (and caches) only
    runs that are missing."""
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    store1 = f1._load_runs(f1._run_config())
    maps = {}
    for K in (10, 300):
        maps[f"K{K}"] = [np.array(store1["runs"][f"K{K}_seed{s}_random"]["Y"])
                         if f"K{K}_seed{s}_random" in store1["runs"]
                         else f1.cached_run(store1, X, labels, K, s)[0] for s in SEEDS]
    store2 = f2._load_runs(f2._run_config())
    need = [f"alpha{a}_seed{s}" for a in f2.ALPHAS for s in SEEDS]
    if all(k in store2["runs"] for k in need):
        for a in f2.ALPHAS:
            maps[f"alpha{a}"] = [np.array(store2["runs"][f"alpha{a}_seed{s}"]["Y"]) for s in SEEDS]
    else:
        maps2, _ = f2.run_all(X, labels)
        for a in f2.ALPHAS:
            maps[f"alpha{a}"] = [maps2[a][s] for s in SEEDS]
    return X, labels, maps


def update_metrics(section, data):
    """Write one section of fig03_metrics.json, keeping the others."""
    d = json.load(open(METRICS_FILE)) if METRICS_FILE.exists() else {}
    d[section] = data
    _save_json(d, METRICS_FILE)


def _ranges(mask, k):
    """Contiguous k-ranges where mask is True, as [[k_first, k_last], ...]."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append([int(k[start]), int(k[i - 1])])
            start = None
    if start is not None:
        out.append([int(k[start]), int(k[-1])])
    return out


def compute_rnx(X, maps):
    R_high = rank_matrix(X)
    curves, aucs = {}, {}
    for key, Ys in maps.items():
        rs = [rnx_curve(R_high, Y) for Y in Ys]
        curves[key] = np.array([r for r, _ in rs])
        aucs[key] = [a for _, a in rs]
    k = np.arange(1, len(X) - 1)
    best = np.maximum(curves["K10"].mean(0), curves["K300"].mean(0))
    short = best - curves["alpha0.5"].mean(0)
    data = {
        "definition": "R_NX(k) = ((n-1) Q_NX(k) - k) / (n-1-k), Q_NX from the co-ranking matrix; "
                      "AUC = sum_k R_NX(k)/k / sum_k 1/k, k = 1..n-2",
        "k": k.tolist(),
        "maps": {key: {"description": MAPS[key][0], "alpha": MAPS[key][1],
                       "auc_per_seed": dict(zip(map(str, SEEDS), aucs[key])),
                       "auc_mean": float(np.mean(aucs[key])), "auc_sd": float(np.std(aucs[key], ddof=1)),
                       "rnx_mean": np.round(curves[key].mean(0), 5).tolist(),
                       "rnx_min": np.round(curves[key].min(0), 5).tolist(),
                       "rnx_max": np.round(curves[key].max(0), 5).tolist()} for key in maps},
        "multiscale_vs_best_single": {
            "rule": f"alpha = 1/2 mean curve vs max(K = 10, K = 300 mean curves); shortfall > {SHORTFALL_TOL}",
            "max_shortfall": float(short.max()), "k_at_max_shortfall": int(k[short.argmax()]),
            "k_ranges_shortfall_gt_tol": _ranges(short > SHORTFALL_TOL, k),
            "better_single_at_those_k": [("K10" if curves["K10"].mean(0)[a - 1] >= curves["K300"].mean(0)[a - 1]
                                          else "K300") for a, _ in _ranges(short > SHORTFALL_TOL, k)]},
    }
    return data


# --------------------------------------------------------------------------- #
def draw_rnx(fig, ax, data, fs):
    k = np.array(data["k"])
    for key in SLIDE_MAPS:
        m = data["maps"][key]
        st = LINE[key]
        # min-max over seeds, light, only up to BAND_K_MAX (beyond it all curves fall to 0 and the
        # overlapping bands would merge into a grey blot)
        b = k <= BAND_K_MAX
        ax.fill_between(k[b], np.array(m["rnx_min"])[b], np.array(m["rnx_max"])[b], color=st["color"],
                        alpha=BAND_ALPHA, lw=0, zorder=2)
        label = f"{st[fs['legend_names']]}{fs.get('auc_sep', chr(10))}AUC {m['auc_mean']:.2f}"
        ax.plot(k, m["rnx_mean"], color=st["color"], ls=st["ls"], lw=fs["lw"] * (1.25 if key == "K300" else 1),
                label=label, zorder=3,
                dash_capstyle="round", solid_capstyle="round")
    ax.set_xscale("log")
    ax.set_xlim(1, k[-1])
    ax.set_ylim(0, 1)
    meaningful_grid(ax)
    ax.xaxis.grid(False, which="both")          # horizontal grid lines only
    # reference lines at the group sizes, labelled just above the plot area (the curves reach 1)
    refs = []
    for kk, name in REF_K:
        ax.axvline(kk, color=MUTED, lw=0.6, ls="-", alpha=0.7, zorder=1)
        refs.append(ax.text(kk, 1.012, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=fs["ref"], color=MUTED))
    # small figures: a reference label that would touch its left neighbour moves up one line
    r = fig.canvas.get_renderer()
    for left, right in zip(refs, refs[1:]):
        if right.get_window_extent(r).x0 < left.get_window_extent(r).x1 + 2:
            right.set_y(right.get_position()[1] + 1.25 * fs["ref"] / 72 * fig.dpi
                        / ax.get_window_extent(r).height)
    ax.set_xlabel("neighbourhood size k", fontsize=fs["axis"])
    ax.set_ylabel("$R_{NX}(k)$", fontsize=fs["axis"])
    ax.tick_params(labelsize=fs["tick"])
    # white, borderless background: the k = 8 reference line passes behind the legend
    # legend in the empty upper area right of the k = 8 reference line (x anchor in data coords)
    # Beamer: one-line entries from k = 1 (the box above the curves, k ~ 1-80), on white so the
    # k = 8 reference line passes behind
    framed = fs.get("legend_white", False)
    ax.legend(loc="upper left", bbox_to_anchor=(fs.get("legend_k", LEGEND_K), 1.0),
              bbox_transform=ax.get_xaxis_transform(),
              frameon=framed, facecolor="white", edgecolor="none", framealpha=1.0,
              fontsize=fs["legend"], handlelength=fs.get("handlelength", 2.2),
              borderaxespad=0.2, borderpad=0.2, labelspacing=fs.get("labelspacing", 0.35))
    if fs["title"]:                       # the Beamer version drops the title (the slide has it)
        ax.set_title("quality at every neighbourhood size", loc="left", fontsize=fs["title"], pad=fs["title_pad"])


# the legend must fit the empty box k ~ 10-80, R_NX > ~0.65 (left of k = 8 line ... below the curves)
SLIDE_FS = dict(title=15, axis=12.5, tick=10.5, legend=9.5, legend_names="label", handlelength=1.8,
                labelspacing=0.45, ref=10, lw=1.8, title_pad=22)
REPORT_FS = dict(title=8.5, axis=7, tick=6, legend=5.6, legend_names="short", handlelength=1.6,
                 labelspacing=0.3, ref=5.5, lw=0.9, title_pad=11)
# real size on a 16:9 Beamer slide (half the text width, 2.9 x 2.4 in), no title
BEAMER_FS = dict(title=None, axis=9, tick=8, legend=8, legend_names="short", handlelength=1.6,
                 labelspacing=0.3, ref=8, lw=1.1, title_pad=0, auc_sep=", ", legend_k=1.0, legend_white=True)


def main():
    if "--plot-only" in sys.argv:          # redraw from fig03_metrics.json, no recomputation
        data = json.load(open(METRICS_FILE))["rnx"]
    else:
        X, labels, maps = load_maps()
        data = compute_rnx(X, maps)
        update_metrics("rnx", data)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    draw_rnx(fig, ax, data, SLIDE_FS)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.12)
    save(fig, OUT / "fig03_rnx")
    plt.close(fig)

    print(f"{'map':>10} | AUC mean ± sd")
    for key, m in data["maps"].items():
        print(f"{key:>10} | {m['auc_mean']:.3f} ± {m['auc_sd']:.3f}")
    s = data["multiscale_vs_best_single"]
    print(f"alpha = 1/2 vs better single scale: max shortfall {s['max_shortfall']:.3f} at k = {s['k_at_max_shortfall']}; "
          f"shortfall > {SHORTFALL_TOL} at k in {s['k_ranges_shortfall_gt_tol']} (better: {s['better_single_at_those_k']})")


if __name__ == "__main__":
    main()

"""Fig. 01 — the perplexity dilemma.

Two t-SNE maps of the same data (two large groups A and B, each with 3
subclusters, plus 4 tiny clusters): a small perplexity keeps the tiny groups but
mixes A and B (placement set by the random initialization); a large perplexity
separates A and B but absorbs the tiny groups.

Run from the repository root:
    python -m multiscale.figures.fig01_perplexity_dilemma          # figures + metrics
    python -m multiscale.figures.fig01_perplexity_dilemma --tune   # parameter search log
"""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from openTSNE import TSNE
from sklearn.neighbors import NearestNeighbors

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import style
from multiscale.figures.style import MUTED, PARENT_DARK, SUB_COLORS, TINY_EDGE, plt, save

OUT = Path(__file__).resolve().parent / "out"
SEEDS = [0, 1, 2, 3, 4]
DATA_SEED = 0

# final values (chosen by `--tune`, see fig01_tuning.json); the data parameters
# are the defaults of make_two_groups_tiny
K_SMALL = 15
K_LARGE = 300

# tuning grid (from the task description, second round)
TUNE_D_TINY = [8.0, 10.0, 12.0]
TUNE_K_SMALL = [10, 15]
TUNE_K_LARGE = [150, 200, 300]


# --------------------------------------------------------------------------- #
# embedding and metrics
# --------------------------------------------------------------------------- #
def embed(X, perplexity, seed, initialization="random"):
    kw = dict(perplexity=perplexity, initialization=initialization, random_state=seed, n_jobs=-1)
    return np.asarray(TSNE(**kw).fit(X))


def metrics(Y, parent, sub, tiny):
    """tiny purity (5-NN), parent purity (15-NN), subcluster-centroid mixing."""
    _, idx = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y)
    idx = idx[:, 1:]                       # drop the point itself
    is_tiny = tiny >= 0
    tiny_purity = np.mean(tiny[idx[is_tiny, :5]] == tiny[is_tiny, None])
    parent_purity = np.mean(parent[idx[~is_tiny, :15]] == parent[~is_tiny, None])
    C = np.array([Y[sub == s].mean(0) for s in range(6)])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    mixing = np.mean(np.argmin(D, 1) // 3 == np.arange(6) // 3)
    return {"tiny_purity": float(tiny_purity), "parent_purity": float(parent_purity),
            "subcluster_mixing": float(mixing)}


def choose_seed(small_by_seed):
    """Lowest mixing among seeds with tiny purity >= 0.8 (ties -> smallest seed)."""
    ok = [s for s in SEEDS if small_by_seed[s]["tiny_purity"] >= 0.8]
    if not ok:
        return None
    return min(ok, key=lambda s: (small_by_seed[s]["subcluster_mixing"], s))


def checks(small, large, small_by_seed):
    mix = [small_by_seed[s]["subcluster_mixing"] for s in SEEDS]
    return {
        "small_tiny_purity>=0.8": small["tiny_purity"] >= 0.8,
        "small_mixing<=4/6": small["subcluster_mixing"] <= 4 / 6 + 1e-9,
        "large_parent_purity>=0.98": large["parent_purity"] >= 0.98,
        "large_mixing==6/6": large["subcluster_mixing"] == 1.0,
        "large_tiny_purity<=0.4": large["tiny_purity"] <= 0.4,
        "small_mixing_varies_over_seeds": len(set(mix)) > 1,
    }


def run_all(X, labels, k_small, k_large):
    small_maps, large_maps, small_m, large_m = {}, {}, {}, {}
    for s in SEEDS:
        small_maps[s] = embed(X, k_small, s)
        large_maps[s] = embed(X, k_large, s)
        small_m[s] = metrics(small_maps[s], *labels)
        large_m[s] = metrics(large_maps[s], *labels)
    return small_maps, large_maps, small_m, large_m


# --------------------------------------------------------------------------- #
# tuning
# --------------------------------------------------------------------------- #
def tune():
    """Evaluate the grid; pick smallest d_tiny, then K_small, then K_large that passes."""
    log, chosen = [], None
    for d_tiny in TUNE_D_TINY:
        X, *labels = make_two_groups_tiny(d_tiny=d_tiny, seed=DATA_SEED)
        small = {k: {s: metrics(embed(X, k, s), *labels) for s in SEEDS} for k in TUNE_K_SMALL}
        large = {k: {s: metrics(embed(X, k, s), *labels) for s in SEEDS} for k in TUNE_K_LARGE}
        for ks in TUNE_K_SMALL:
            for kl in TUNE_K_LARGE:
                seed = choose_seed(small[ks])
                entry = {"d_tiny": d_tiny, "K_small": ks, "K_large": kl, "shown_seed": seed,
                         "small": small[ks], "large": large[kl]}
                if seed is not None:
                    entry["checks"] = checks(small[ks][seed], large[kl][seed], small[ks])
                    core = {k: v for k, v in entry["checks"].items() if k != "small_mixing_varies_over_seeds"}
                    entry["pass"] = all(core.values())
                else:
                    entry["pass"] = False
                log.append(entry)
                print(f"d_tiny={d_tiny:4.1f} K_small={ks:3d} K_large={kl:3d} seed={seed} "
                      f"small={_fmt(small[ks].get(seed))} large={_fmt(large[kl].get(seed))} "
                      f"pass={entry['pass']}", flush=True)
                if entry["pass"] and chosen is None:
                    chosen = entry
        if chosen is not None:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fig01_tuning.json", "w") as f:
        json.dump({"chosen": None if chosen is None else
                   {k: chosen[k] for k in ("d_tiny", "K_small", "K_large", "shown_seed")},
                   "grid": log}, f, indent=1)
    print("chosen:", None if chosen is None else {k: chosen[k] for k in ("d_tiny", "K_small", "K_large")})


def _fmt(m):
    if m is None:
        return "-"
    return "/".join(f"{m[k]:.2f}" for k in ("tiny_purity", "parent_purity", "subcluster_mixing"))


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def draw_map(ax, Y, sub, tiny, parent, s_pt=6, s_tiny=30, circles=False, lw=0.6):
    colors = np.array(SUB_COLORS)
    rest = sub >= 0
    order = np.random.default_rng(0).permutation(np.flatnonzero(rest))   # no colour on top by order
    ax.scatter(Y[order, 0], Y[order, 1], s=s_pt, c=colors[sub[order]], alpha=0.8,
               linewidths=0, rasterized=True)
    for t in range(tiny.max() + 1):
        m = tiny == t
        ax.scatter(Y[m, 0], Y[m, 1], s=s_tiny, c=PARENT_DARK[parent[m][0]],
                   edgecolors=TINY_EDGE, linewidths=lw, zorder=3)
        if circles:
            c = Y[m].mean(0)
            span = np.ptp(Y, axis=0).max()
            r = np.linalg.norm(Y[m] - c, axis=1).max() + 0.025 * span
            ax.add_patch(Circle(c, r, fill=False, ec=TINY_EDGE, lw=lw, zorder=4))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color("#888888")


def legend_handles(ms_pt, ms_tiny):
    return [
        Line2D([], [], ls="", marker="o", ms=ms_pt, mfc=SUB_COLORS[1], mec="none", label="group A"),
        Line2D([], [], ls="", marker="o", ms=ms_pt, mfc=SUB_COLORS[4], mec="none", label="group B"),
        Line2D([], [], ls="", marker="o", ms=ms_tiny, mfc=PARENT_DARK[0], mec=TINY_EDGE,
               mew=0.6, label="tiny groups"),
    ]


def dilemma_figure(Y_small, Y_large, labels, k_small, k_large, report=False):
    parent, sub, tiny = labels
    if report:
        size, s_pt, s_tiny, fs_t, fs_c, fs_l, lw = (6.3, 2.9), 1.5, 9, 8.5, 6.5, 6.5, 0.4
        ms_pt, ms_tiny = 3, 4
    else:
        size, s_pt, s_tiny, fs_t, fs_c, fs_l, lw = (12, 5.4), 6, 30, 17, 13, 13, 0.7
        ms_pt, ms_tiny = 6, 8
    fig, axes = plt.subplots(1, 2, figsize=size)
    panels = [
        (Y_small, f"small perplexity ($K$ = {k_small})",
         "tiny groups kept · A and B mixed, placement set by the initialization", True),
        (Y_large, f"large perplexity ($K$ = {k_large})",
         "A and B separated · tiny groups absorbed", False),
    ]
    for ax, (Y, title, caption, circ) in zip(axes, panels):
        draw_map(ax, Y, sub, tiny, parent, s_pt=s_pt, s_tiny=s_tiny, circles=circ, lw=lw)
        ax.set_title(title, loc="left", fontsize=fs_t, pad=6)
        ax.text(0.0, -0.035, caption, transform=ax.transAxes, ha="left", va="top",
                fontsize=fs_c, color=MUTED)
    fig.legend(handles=legend_handles(ms_pt, ms_tiny), loc="lower center", ncol=3,
               fontsize=fs_l, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.14, wspace=0.06)
    return fig


def seeds_figure(maps, titles, labels):
    parent, sub, tiny = labels
    fig, axes = plt.subplots(1, len(maps), figsize=(15, 3.6))
    for ax, Y, title in zip(axes, maps, titles):
        draw_map(ax, Y, sub, tiny, parent, s_pt=3, s_tiny=16, lw=0.5)
        ax.set_title(title, loc="left", fontsize=13, pad=4)
    fig.legend(handles=legend_handles(5, 6), loc="lower center", ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.1, wspace=0.05)
    return fig


# --------------------------------------------------------------------------- #
def main():
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    small_maps, large_maps, small_m, large_m = run_all(X, labels, K_SMALL, K_LARGE)
    seed = choose_seed(small_m)
    if seed is None:
        raise SystemExit("no seed has small-perplexity tiny purity >= 0.8")
    pca_map = embed(X, K_SMALL, DATA_SEED, initialization="pca")
    acc = checks(small_m[seed], large_m[seed], small_m)

    from inspect import signature
    data_params = {k: v.default for k, v in signature(make_two_groups_tiny).parameters.items()}
    result = {
        "data_params": data_params,
        "K_small": K_SMALL, "K_large": K_LARGE,
        "tsne": "openTSNE defaults, initialization='random', random_state=seed",
        "shown_seed": seed,
        "seed_rule": "lowest small-K subcluster mixing among seeds with small-K tiny purity >= 0.8",
        "shown": {"small": small_m[seed], "large": large_m[seed]},
        "per_seed": {str(s): {"small": small_m[s], "large": large_m[s]} for s in SEEDS},
        "small_pca_init_seed0": metrics(pca_map, *labels),
        "acceptance": acc,
        "tuning": ("first round (d_tiny in [2, 4], d_parent in [15, 25], K_small in {5,10,15}, "
                   "K_large in {150,200,300}) failed: tiny clusters inside their host's shell. "
                   "Second round: d_tiny in {8,10,12}, smallest passing used; "
                   "see fig01_tuning.json. No fallback (n_tiny / sd_tiny) used."),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fig01_metrics.json", "w") as f:
        json.dump(result, f, indent=1)

    fig = dilemma_figure(small_maps[seed], large_maps[seed], labels, K_SMALL, K_LARGE)
    save(fig, OUT / "fig01_perplexity_dilemma")
    plt.close(fig)
    fig = dilemma_figure(small_maps[seed], large_maps[seed], labels, K_SMALL, K_LARGE, report=True)
    save(fig, OUT / "fig01_perplexity_dilemma_report")
    plt.close(fig)
    fig = seeds_figure([small_maps[s] for s in SEEDS[:4]] + [pca_map],
                       [f"$K$ = {K_SMALL}, random init, seed {s}" for s in SEEDS[:4]]
                       + [f"$K$ = {K_SMALL}, PCA init"], labels)
    save(fig, OUT / "fig01_seeds_small_K")
    plt.close(fig)

    # summary ------------------------------------------------------------------
    print(f"data: {data_params}")
    print(f"K_small = {K_SMALL}, K_large = {K_LARGE}, shown seed = {seed}")
    print(f"{'seed':>6} | {'small: tiny  parent  mix':>26} | {'large: tiny  parent  mix':>26}")
    for s in SEEDS:
        a, b = small_m[s], large_m[s]
        mark = " *" if s == seed else ""
        print(f"{s:>6} | {a['tiny_purity']:11.3f} {a['parent_purity']:7.3f} {a['subcluster_mixing']:5.2f}"
              f" | {b['tiny_purity']:11.3f} {b['parent_purity']:7.3f} {b['subcluster_mixing']:5.2f}{mark}")
    p = result["small_pca_init_seed0"]
    print(f"{'pca':>6} | {p['tiny_purity']:11.3f} {p['parent_purity']:7.3f} {p['subcluster_mixing']:5.2f} |")
    for k, v in acc.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune()
    else:
        main()

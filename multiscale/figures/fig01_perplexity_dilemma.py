"""Fig. 01 — the perplexity dilemma.

Two t-SNE maps of the same data (two large groups A and B, each with 3
subclusters, plus 4 tiny clusters): a small perplexity keeps the tiny groups but
mixes A and B (placement set by the random initialization); a large perplexity
separates A and B but absorbs the tiny groups.

Run from the repository root:
    python -m multiscale.figures.fig01_perplexity_dilemma          # figures + metrics
    python -m multiscale.figures.fig01_perplexity_dilemma --tune   # earlier parameter search

Every t-SNE run is written to ``out/fig01_runs.json`` as soon as it finishes
(embedding + metrics); a rerun with the same settings reuses it, so an
interrupted job resumes where it stopped.
"""

import json
import os
import sys
import time
from inspect import signature
from pathlib import Path

import openTSNE

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from openTSNE import TSNE
from sklearn.neighbors import NearestNeighbors

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import style
from multiscale.figures.style import MUTED, PARENT_DARK, SUB_COLORS, TINY_EDGE, plt, save

OUT = Path(__file__).resolve().parent / "out"
RUNS_FILE = OUT / "fig01_runs.json"
SEEDS = [0, 1, 2, 3, 4]
DATA_SEED = 0
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

# final values; the data parameters are the defaults of make_two_groups_tiny
# (d_tiny = 6). The earlier search is logged in fig01_tuning.json.
K_SMALL = 10
K_LARGE = 300

# metric neighbourhoods
NN_TINY = 5
NN_PARENT = 15

# grid of the earlier tuning round (`--tune`, kept for the record)
TUNE_D_TINY = [8.0, 10.0, 12.0]
TUNE_K_SMALL = [10, 15]
TUNE_K_LARGE = [150, 200, 300]


# --------------------------------------------------------------------------- #
# embedding and metrics
# --------------------------------------------------------------------------- #
def embed(X, perplexity, seed, initialization="random"):
    kw = dict(perplexity=perplexity, initialization=initialization, random_state=seed, n_jobs=N_JOBS)
    return np.asarray(TSNE(**kw).fit(X))


def gap_ratios(Y, tiny):
    """Per tiny cluster c: median over c of the distance to the nearest non-tiny
    point, divided by the median nearest-neighbour distance among non-tiny points."""
    rest = tiny < 0
    nn = NearestNeighbors(n_neighbors=2).fit(Y[rest])
    scale = np.median(nn.kneighbors(Y[rest])[0][:, 1])        # [:, 0] is the point itself
    return [float(np.median(nn.kneighbors(Y[tiny == t], n_neighbors=1)[0][:, 0]) / scale)
            for t in range(tiny.max() + 1)]


def metrics(Y, parent, sub, tiny):
    """tiny purity (5-NN), parent purity (15-NN), subcluster-centroid mixing, gap ratio."""
    _, idx = NearestNeighbors(n_neighbors=NN_PARENT + 1).fit(Y).kneighbors(Y)
    idx = idx[:, 1:]                       # drop the point itself
    is_tiny = tiny >= 0
    tiny_purity = np.mean(tiny[idx[is_tiny, :NN_TINY]] == tiny[is_tiny, None])
    parent_purity = np.mean(parent[idx[~is_tiny, :NN_PARENT]] == parent[~is_tiny, None])
    C = np.array([Y[sub == s].mean(0) for s in range(6)])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    mixing = np.mean(np.argmin(D, 1) // 3 == np.arange(6) // 3)
    gaps = gap_ratios(Y, tiny)
    return {"tiny_purity": float(tiny_purity), "parent_purity": float(parent_purity),
            "subcluster_mixing": float(mixing), "gap_ratio": gaps, "gap_ratio_mean": float(np.mean(gaps))}


def choose_seed(small_by_seed):
    """Lowest mixing among seeds with tiny purity >= 0.8 (ties -> smallest seed)."""
    ok = [s for s in SEEDS if small_by_seed[s]["tiny_purity"] >= 0.8]
    if not ok:
        return None
    return min(ok, key=lambda s: (small_by_seed[s]["subcluster_mixing"], s))


def checks(small, large, small_by_seed=None):
    """Acceptance checks on one (small-K, large-K) pair of maps. Gap thresholds are guide values."""
    return {
        "small_tiny_purity>=0.8": small["tiny_purity"] >= 0.8,
        "small_mixing<=4/6": small["subcluster_mixing"] <= 4 / 6 + 1e-9,
        "small_mean_gap>=2 (guide)": small["gap_ratio_mean"] >= 2.0,
        "large_parent_purity>=0.98": large["parent_purity"] >= 0.98,
        "large_mixing==6/6": large["subcluster_mixing"] == 1.0,
        "large_mean_gap<=1.5 (guide)": large["gap_ratio_mean"] <= 1.5,
    }


def _run_config():
    data_params = {k: v.default for k, v in signature(make_two_groups_tiny).parameters.items()}
    return {"data_params": data_params, "openTSNE": openTSNE.__version__,
            "tsne": "openTSNE defaults, random_state=seed"}


def _load_runs(config):
    if RUNS_FILE.exists():
        with open(RUNS_FILE) as f:
            store = json.load(f)
        if store.get("config") == config:
            return store
        print(f"{RUNS_FILE.name}: settings changed, starting afresh", flush=True)
    return {"config": config, "runs": {}}


def _save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def cached_run(store, X, labels, perplexity, seed, initialization="random"):
    """Embedding + metrics for one run; computed once, then read from RUNS_FILE."""
    key = f"K{perplexity}_seed{seed}_{initialization}"
    if key not in store["runs"]:
        t0 = time.time()
        Y = np.round(embed(X, perplexity, seed, initialization), 4)
        store["runs"][key] = {"perplexity": perplexity, "seed": seed, "initialization": initialization,
                              "seconds": round(time.time() - t0, 1), "metrics": metrics(Y, *labels),
                              "Y": Y.tolist()}
        _save_json(store, RUNS_FILE)
        print(f"  {key}: {store['runs'][key]['seconds']} s  {_fmt(store['runs'][key]['metrics'])}", flush=True)
    else:
        print(f"  {key}: cached", flush=True)
    Y = np.array(store["runs"][key]["Y"])
    return Y, metrics(Y, *labels)


def run_all(store, X, labels, k_small, k_large):
    small_maps, large_maps, small_m, large_m = {}, {}, {}, {}
    for s in SEEDS:
        small_maps[s], small_m[s] = cached_run(store, X, labels, k_small, s)
        large_maps[s], large_m[s] = cached_run(store, X, labels, k_large, s)
    return small_maps, large_maps, small_m, large_m


# --------------------------------------------------------------------------- #
# tuning
# --------------------------------------------------------------------------- #
def tune():
    """Earlier search (kept for the record): evaluate the grid; pick the smallest
    d_tiny, then K_small, then K_large that passes. Overwrites fig01_tuning.json."""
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
    keys = ("tiny_purity", "parent_purity", "subcluster_mixing", "gap_ratio_mean")
    return "/".join(f"{m[k]:.2f}" for k in keys if k in m)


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
        size, s_pt, s_tiny, fs_t, fs_c, fs_l, lw = (6.3, 2.9), 1.5, 9, 8.5, 5.6, 6.5, 0.4
        ms_pt, ms_tiny = 3, 4
    else:
        size, s_pt, s_tiny, fs_t, fs_c, fs_l, lw = (12, 5.4), 6, 30, 17, 11.5, 13, 0.7
        ms_pt, ms_tiny = 6, 8
    fig, axes = plt.subplots(1, 2, figsize=size)
    panels = [
        (Y_small, f"small perplexity (K = {k_small})",
         "tiny groups kept · A and B mixed, placement set by the initialization", True),
        (Y_large, f"large perplexity (K = {k_large})",
         "A and B separated · tiny groups no longer stand apart", False),
    ]
    for ax, (Y, title, caption, circ) in zip(axes, panels):
        draw_map(ax, Y, sub, tiny, parent, s_pt=s_pt, s_tiny=s_tiny, circles=circ, lw=lw)
        ax.set_title(title, loc="left", fontsize=fs_t, pad=6)
        ax.text(0.0, -0.035, caption, transform=ax.transAxes, ha="left", va="top",
                fontsize=fs_c, color=MUTED)
    fig.legend(handles=legend_handles(ms_pt, ms_tiny), loc="lower center", ncol=3,
               fontsize=fs_l, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.14, wspace=0.09)
    return fig


def seeds_figure(maps, titles, labels, suptitle):
    parent, sub, tiny = labels
    fig, axes = plt.subplots(1, len(maps), figsize=(15, 3.9))
    for ax, Y, title in zip(axes, maps, titles):
        draw_map(ax, Y, sub, tiny, parent, s_pt=3, s_tiny=16, lw=0.5)
        ax.set_title(title, loc="left", fontsize=13, pad=4)
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=15)
    fig.legend(handles=legend_handles(5, 6), loc="lower center", ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.1, wspace=0.05)
    return fig


# --------------------------------------------------------------------------- #
def main():
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    config = _run_config()
    store = _load_runs(config)
    print(f"n = {len(X)}, n_jobs = {N_JOBS}, K_small = {K_SMALL}, K_large = {K_LARGE}", flush=True)
    small_maps, large_maps, small_m, large_m = run_all(store, X, labels, K_SMALL, K_LARGE)
    pca_map, pca_m = cached_run(store, X, labels, K_SMALL, DATA_SEED, initialization="pca")

    seed = choose_seed(small_m)
    seed_note = "lowest small-K subcluster mixing among seeds with small-K tiny purity >= 0.8"
    if seed is None:   # no tuning: show the lowest-mixing seed anyway and report it
        seed = min(SEEDS, key=lambda s: (small_m[s]["subcluster_mixing"], s))
        seed_note = "NO seed reached small-K tiny purity >= 0.8; fallback: lowest small-K mixing"
    acc = checks(small_m[seed], large_m[seed])

    result = {
        **config,
        "K_small": K_SMALL, "K_large": K_LARGE, "initialization": "random", "seeds": SEEDS,
        "n_jobs": N_JOBS,
        "metric_definitions": {
            "tiny_purity": f"mean over tiny points of the fraction of their {NN_TINY} nearest map "
                           "neighbours in the same tiny cluster",
            "parent_purity": f"mean over non-tiny points of the fraction of their {NN_PARENT} nearest "
                             "map neighbours with the same parent",
            "subcluster_mixing": "fraction of the 6 subcluster centroids whose nearest other centroid "
                                 "has the same parent",
            "gap_ratio": "per tiny cluster: median over its points of the distance to the nearest "
                         "non-tiny point / median nearest-neighbour distance among non-tiny points",
        },
        "shown_seed": seed,
        "seed_rule": seed_note,
        "shown": {"small": small_m[seed], "large": large_m[seed]},
        "checks_on_shown_seed": acc,
        "checks_per_seed": {str(s): checks(small_m[s], large_m[s]) for s in SEEDS},
        "per_seed": {str(s): {"small": small_m[s], "large": large_m[s]} for s in SEEDS},
        "small_pca_init_seed0": pca_m,
        "history": ("earlier tuning (d_tiny in {8, 10, 12}, K_small in {10, 15}, K_large in "
                    "{150, 200, 300}) is logged in fig01_tuning.json; final values d_tiny = 6, "
                    "K_small = 10, K_large = 300 were set directly, without further tuning."),
    }
    _save_json(result, OUT / "fig01_metrics.json")

    fig = dilemma_figure(small_maps[seed], large_maps[seed], labels, K_SMALL, K_LARGE)
    save(fig, OUT / "fig01_perplexity_dilemma")
    plt.close(fig)
    fig = dilemma_figure(small_maps[seed], large_maps[seed], labels, K_SMALL, K_LARGE, report=True)
    save(fig, OUT / "fig01_perplexity_dilemma_report")
    plt.close(fig)
    fig = seeds_figure([small_maps[s] for s in SEEDS[:4]] + [pca_map],
                       [f"random init, seed {s}" for s in SEEDS[:4]] + ["PCA init"], labels,
                       f"small perplexity (K = {K_SMALL}): the initialization decides where A and B land")
    save(fig, OUT / "fig01_seeds_small_K")
    plt.close(fig)

    # summary ------------------------------------------------------------------
    print(f"\ndata: {config['data_params']}")
    print(f"K_small = {K_SMALL}, K_large = {K_LARGE}, shown seed = {seed} ({seed_note})")
    cols = ("tiny_purity", "gap_ratio_mean", "parent_purity", "subcluster_mixing")
    print(f"{'K':>4} {'seed':>5} | {'tiny pur':>8} {'mean gap':>8} {'par pur':>8} {'mixing':>6}")
    rows = [(K_LARGE if lg else K_SMALL, s, (large_m if lg else small_m)[s]) for lg in (0, 1) for s in SEEDS]
    rows.insert(len(SEEDS), (K_SMALL, "pca", pca_m))
    for k, s, m in rows:
        mark = " *" if s == seed else ""
        print(f"{k:>4} {s:>5} | " + " ".join(f"{m[c]:8.3f}" for c in cols[:3])
              + f" {round(6 * m['subcluster_mixing']):>4d}/6{mark}")
    for k, v in acc.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune()
    else:
        main()

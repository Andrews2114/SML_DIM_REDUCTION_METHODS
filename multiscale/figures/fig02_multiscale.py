"""Fig. 02 — global multiscale t-SNE.

Same data as fig01. The affinities mix a small and a large perplexity,

    P_alpha = alpha * P_s + (1 - alpha) * P_l        (alpha = weight on the SMALL scale),

with K_s = 10 and K_l = 300. Left panel: the conditional weights p_{j|i} of one
tiny point over all its neighbours (exact, dense, in the original 50-D space) for
P_s, P_l and the alpha = 1/2 mixture. Right panel: the multiscale map.

Run from the repository root:
    python -m multiscale.figures.fig02_multiscale
    python -m multiscale.figures.fig02_multiscale --multiscale-only   # skip the alpha x seeds grid

Every t-SNE run is written to ``out/fig02_runs.json`` as soon as it finishes; a rerun
with the same settings reuses it.
"""

import json
import os
import sys
import time
from inspect import signature
from pathlib import Path

import numpy as np
import openTSNE
from matplotlib.gridspec import GridSpec
from openTSNE import TSNE

from multiscale.affinity import conditional_row, mix_affinities, multiscale_sanity_check, perplexity_affinities
from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import style
from multiscale.figures.fig01_perplexity_dilemma import _save_json, draw_map, legend_handles
from multiscale.figures.style import MUTED, TEXT, plt, save
from multiscale.metrics import metrics

OUT = Path(__file__).resolve().parent / "out"
RUNS_FILE = OUT / "fig02_runs.json"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
DATA_SEED = 0

K_S, K_L = 10, 300
ALPHAS = [0.25, 0.5, 0.75]
SEEDS = [0, 1, 2, 3, 4]
SHOWN_ALPHA, SHOWN_SEED = 0.5, 0          # seed 0 = the seed shown in fig01
SKETCH_ALPHA = 0.5
CLIP = 1e-6                               # sketch: weights below are not drawn (lines end there)

# "multiscale wins" for an alpha if on >= WIN_SEEDS of the 5 seeds all of these hold
WIN_SEEDS = 4
WIN_RULE = {"tiny_purity>=0.8": lambda m: m["tiny_purity"] >= 0.8,
            "mean_gap>=1.8": lambda m: m["gap_ratio_mean"] >= 1.8,
            "parent_purity>=0.98": lambda m: m["parent_purity"] >= 0.98,
            "mixing==6/6": lambda m: m["subcluster_mixing"] == 1.0}

FRACTION = {0.25: "1/4", 0.5: "1/2", 0.75: "3/4"}
BAND_NAMES = ["own tiny group", "host subcluster", "rest of group A", "group B"]
BAND_FILL = ["#f3f3f3", "#e6e6e6"]        # alternating, light


# --------------------------------------------------------------------------- #
# runs (cached)
# --------------------------------------------------------------------------- #
def _run_config():
    data_params = {k: v.default for k, v in signature(make_two_groups_tiny).parameters.items()}
    return {"data_params": data_params, "openTSNE": openTSNE.__version__, "K_s": K_S, "K_l": K_L,
            "affinities": "alpha * P_s + (1 - alpha) * P_l, PerplexityBasedNN(method='exact').P, "
                          "PrecomputedAffinities",
            "tsne": "TSNE(random_state=seed, n_jobs).fit(affinities=..., initialization='random'), "
                    "other settings default"}


def _load_runs(config):
    if RUNS_FILE.exists():
        with open(RUNS_FILE) as f:
            store = json.load(f)
        if store.get("config") == config:
            return store
        print(f"{RUNS_FILE.name}: settings changed, starting afresh", flush=True)
    return {"config": config, "runs": {}}


def run_all(X, labels):
    """maps[alpha][seed], metrics[alpha][seed]; each run cached in RUNS_FILE as it finishes."""
    store = _load_runs(_run_config())
    P_s = P_l = None
    maps, mets = {}, {}
    for alpha in ALPHAS:
        maps[alpha], mets[alpha] = {}, {}
        for seed in SEEDS:
            key = f"alpha{alpha}_seed{seed}"
            if key not in store["runs"]:
                if P_s is None:                   # exact neighbours: deterministic, build once
                    P_s = perplexity_affinities(X, K_S, n_jobs=N_JOBS)
                    P_l = perplexity_affinities(X, K_L, n_jobs=N_JOBS)
                t0 = time.time()
                aff = mix_affinities(P_s, P_l, alpha)
                Y = TSNE(n_jobs=N_JOBS, random_state=seed).fit(affinities=aff, initialization="random")
                Y = np.round(np.asarray(Y), 4)
                store["runs"][key] = {"alpha": alpha, "seed": seed, "seconds": round(time.time() - t0, 1),
                                      "metrics": metrics(Y, *labels), "Y": Y.tolist()}
                _save_json(store, RUNS_FILE)
                print(f"  {key}: {store['runs'][key]['seconds']} s", flush=True)
            Y = np.array(store["runs"][key]["Y"])
            maps[alpha][seed], mets[alpha][seed] = Y, metrics(Y, *labels)
    return maps, mets


# --------------------------------------------------------------------------- #
# neighbour-weight sketch data
# --------------------------------------------------------------------------- #
def _bands(cat, n_cat=4):
    """Contiguous rank bands (1-based, inclusive) for categories 0..n_cat-1 in rank order.
    Each boundary is the rank that misplaces the fewest points (majority rule)."""
    ranks = np.arange(1, len(cat) + 1)
    starts = [1]
    for k in range(n_cat - 1):
        lo = starts[-1]
        cand = np.arange(lo + 1, len(cat) + 1)
        miss = [np.sum((cat <= k) & (ranks >= t)) + np.sum((cat > k) & (ranks < t) & (ranks >= lo))
                for t in cand]
        starts.append(int(cand[int(np.argmin(miss))]))
    ends = [s - 1 for s in starts[1:]] + [len(cat)]
    bands = []
    for k, (a, b) in enumerate(zip(starts, ends)):
        r = ranks[cat == k]
        bands.append({"name": BAND_NAMES[k], "band": [a, b], "n_points": int(len(r)),
                      "ranks_min_max": [int(r.min()), int(r.max())],
                      "n_outside_band": int(np.sum((r < a) | (r > b))),
                      "contiguous": bool(r.min() == a and r.max() == b and len(r) == b - a + 1)})
    return bands


def sketch_data(X, parent, sub, tiny, alpha=SKETCH_ALPHA):
    m = tiny == 0
    centre = X[m].mean(0)
    members = np.flatnonzero(m)
    i = int(members[np.argmin(np.linalg.norm(X[m] - centre, axis=1))])
    host = int(np.argmin([np.linalg.norm(X[sub == s].mean(0) - centre) for s in range(6)]))
    others = np.delete(np.arange(len(X)), i)
    d2 = ((X[others] - X[i]) ** 2).sum(1)
    order = np.argsort(d2, kind="stable")
    ps, pl = conditional_row(d2, K_S)[order], conditional_row(d2, K_L)[order]
    o = others[order]
    cat = np.where(tiny[o] == 0, 0, np.where(sub[o] == host, 1, np.where(parent[o] == parent[i], 2, 3)))
    perp = lambda p: float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    return {"i": i, "tiny_cluster": 0, "host_subcluster": host, "parent": int(parent[i]), "alpha": alpha,
            "ranks": np.arange(1, len(o) + 1), "ps": ps, "pl": pl, "mix": alpha * ps + (1 - alpha) * pl,
            "bands": _bands(cat), "perplexity_check": {"K_s": perp(ps), "K_l": perp(pl)}}


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def _fit_text(fig, t, max_w):
    """Break text t onto two lines (at the space nearest its middle) if wider than max_w px."""
    r = fig.canvas.get_renderer()
    if t.get_window_extent(r).width <= max_w:
        return
    words = t.get_text().split(" ")
    if len(words) > 1:
        cut = int(np.argmin([abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))) for k in range(1, len(words))])) + 1
        t.set_text(" ".join(words[:cut]) + "\n" + " ".join(words[cut:]))


def draw_sketch(fig, ax, S, fs):
    ranks = S["ranks"]
    n = ranks[-1]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.85, n * 1.12)
    ax.set_ylim(CLIP, 0.5)

    # background bands + labels (top, muted, small). Labels wider than their band are broken onto
    # two lines; then all labels share one font size, shrunk if needed so that every label keeps
    # >= 12 % of its band's width clear on each side.
    r = fig.canvas.get_renderer()
    labels = []
    for k, b in enumerate(S["bands"]):
        lo, hi = b["band"][0] - 0.5, b["band"][1] + 0.5
        if k == len(S["bands"]) - 1:
            hi = n * 1.12
        if k == 0:
            lo = 0.85
        ax.axvspan(lo, hi, color=BAND_FILL[k % 2], lw=0, zorder=0)
        t = ax.text(np.sqrt(lo * hi), 0.99, b["name"], transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=fs["band"], color=MUTED, linespacing=1.0)
        band_px = ax.transData.transform([(hi, 1)])[0, 0] - ax.transData.transform([(lo, 1)])[0, 0]
        _fit_text(fig, t, 0.76 * band_px)
        labels.append((t, band_px))
    scale = min(1.0, min(0.76 * w / t.get_window_extent(r).width for t, w in labels))
    for t, _ in labels:
        t.set_fontsize(fs["band"] * scale)
    # small figures: never below band_min; a label still wider than its band then turns vertical
    if fs.get("band_min") and fs["band"] * scale < fs["band_min"]:
        for t, band_px in labels:
            t.set_fontsize(fs["band_min"])
            if t.get_window_extent(r).width > 0.96 * band_px:
                raise RuntimeError(f"band label {t.get_text()!r} wider than its band at {fs['band_min']} pt")

    lines = [("ps", "small scale $P_s$", "#4a4a4a", (0, (4, 2.2)), fs["lw"]),
             ("pl", r"large scale $P_\ell$", "#a3a3a3", (0, (1, 1.6)), fs["lw"] * 1.25),
             ("mix", "mixture", "black", "-", fs["lw"])]
    for key, label, color, ls, lw in lines:
        y = np.where(S[key] >= CLIP, S[key], np.nan)          # each line ends where it drops below CLIP
        ax.plot(ranks, y, color=color, ls=ls, lw=lw, zorder=3, label=label,
                solid_capstyle="round", dash_capstyle="round")
    # one compact legend in the empty lower-left corner (own-tiny-group band, below 1e-4)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=fs["line"],
                    handlelength=2.6, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.4)
    if fs.get("band_min"):
        _drop_band_labels(fig, ax, [t for t, _ in labels], leg)

    ax.set_xlabel("neighbours of one point, nearest first", fontsize=fs["axis"])
    ax.set_ylabel("weight", fontsize=fs["axis"])
    ax.tick_params(labelsize=fs["tick"], which="both", width=0.5)
    ax.tick_params(which="minor", length=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _drop_band_labels(fig, ax, texts, legend, step=0.01):
    """Small figures: move each band label down from the top until it clears the curves and the
    legend (the curves fill the top of the narrow panel)."""
    r = fig.canvas.get_renderer()
    pts = np.vstack([ln.get_transform().transform(np.column_stack(ln.get_data()))
                     for ln in ax.get_lines()])
    pts = pts[np.isfinite(pts).all(1)]
    leg_bb = legend.get_window_extent(r)
    ax_bb = ax.get_window_extent(r)
    for t in texts:
        t.set_va("top")
        for y in np.arange(0.99, 0.0, -step):
            t.set_y(y)
            bb = t.get_window_extent(r).expanded(1.0, 1.1)
            hit = np.any((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1))
            if not hit and not bb.overlaps(leg_bb) and bb.y0 >= ax_bb.y0:
                break
        else:
            raise RuntimeError(f"no free spot for band label {t.get_text()!r}")


def _caption(fig, ax, text, fontsize, y_fig):
    """Muted caption at figure height y_fig, left-aligned with ax; breaks after '·' (then at
    spaces) only if wider than the axes."""
    r = fig.canvas.get_renderer()
    x = ax.get_position().x0
    t = fig.text(x, y_fig, text, ha="left", va="top", fontsize=fontsize, color=MUTED)
    max_w = ax.get_window_extent(r).width
    if t.get_window_extent(r).width <= max_w:
        return t
    parts = [p.strip() for p in text.split(" · ")]
    lines = []
    for p in parts:                       # greedy over the '·' parts
        trial = (lines[-1] + " · " + p) if lines else p
        t.set_text("\n".join(lines[:-1] + [trial]) if lines else trial)
        if lines and t.get_window_extent(r).width <= max_w:
            lines[-1] = trial
        else:
            lines = (lines[:-1] + [lines[-1] + " ·"] if lines else []) + [p]
    t.set_text("\n".join(lines))
    return t


def multiscale_figure(S, Y, labels, report=False, beamer=False):
    """report: 6.3 in report figure; beamer: real size on a 16:9 Beamer slide (5.4 x 2.5 in)."""
    parent, sub, tiny = labels
    title_pad = 6
    if beamer:
        size = (5.4, 2.5)
        fs = dict(title=9, cap=8, band=8, band_min=7.5, line=8, axis=9, tick=8, legend=8, lw=1.0)
        s_pt, s_tiny, lw_map, ms_pt, ms_tiny = 0.9, 6, 0.35, 3, 4
        margins = dict(left=0.095, right=0.995, top=0.86, bottom=0.30, wspace=0.08)
        ratios = [0.57, 0.43]          # wide sketch: the narrow log bands need ~28 pt for their labels
        title_pad = 3
    elif report:
        size = (6.3, 2.6)
        fs = dict(title=8.5, cap=8, band=5.5, line=6.5, axis=7, tick=6, legend=6.5, lw=0.9)
        s_pt, s_tiny, lw_map, ms_pt, ms_tiny = 1.5, 9, 0.4, 3, 4
        margins = dict(left=0.085, right=0.995, top=0.90, bottom=0.30, wspace=0.12)
        ratios = [0.42, 0.58]          # a little wider than the slide: room for the narrow band labels
    else:
        size = (12, 5.4)
        fs = dict(title=17, cap=11.5, band=9.5, line=12, axis=12.5, tick=10.5, legend=13, lw=1.7)
        s_pt, s_tiny, lw_map, ms_pt, ms_tiny = 6, 30, 0.7, 6, 8
        margins = dict(left=0.065, right=0.995, top=0.92, bottom=0.25, wspace=0.10)
        ratios = [0.38, 0.62]
    fig = plt.figure(figsize=size)
    gs = GridSpec(1, 2, figure=fig, width_ratios=ratios, **margins)
    ax_s, ax_m = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    draw_sketch(fig, ax_s, S, fs)
    draw_map(ax_m, Y, sub, tiny, parent, s_pt=s_pt, s_tiny=s_tiny, circles=True, lw=lw_map)
    ax_s.set_title("one point's neighbours", loc="left", fontsize=fs["title"], pad=title_pad)
    tm = ax_m.set_title(rf"multiscale  ($K_s$ = {K_S}, $K_\ell$ = {K_L}, $\alpha$ = {FRACTION[SHOWN_ALPHA]})",
                        loc="left", fontsize=fs["title"], pad=title_pad)
    if beamer and tm.get_window_extent(fig.canvas.get_renderer()).width > ax_m.get_window_extent().width:
        tm.set_text(tm.get_text().replace("  (", "\n("))

    # the map extends down to the bottom of the sketch's x label; captions on one baseline below
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y_low = inv.transform(ax_s.get_tightbbox(r))[0, 1]
    pm = ax_m.get_position()
    ax_m.set_position([pm.x0, y_low, pm.width, pm.y1 - y_low])
    y_cap = y_low - 0.02
    caps = [_caption(fig, ax_s, r"$P_s$: own tiny group · $P_\ell$: all of group A · mixture: both",
                     fs["cap"], y_cap),
            _caption(fig, ax_m, "tiny groups kept · A and B separated", fs["cap"], y_cap)]
    if beamer:
        # the map's legend is wider than the map at slide size: one column in the empty gap between
        # group A and group B (checked to cover no point)
        leg = ax_m.legend(handles=legend_handles(ms_pt, ms_tiny, tiny_face="white", tiny_mew=0.8),
                          loc="center right", fontsize=fs["legend"], frameon=False, handletextpad=0.3,
                          labelspacing=0.35, borderaxespad=0.2)
        fig.canvas.draw()
        lb = leg.get_window_extent(r)
        P = ax_m.transData.transform(Y)
        if np.any((P[:, 0] > lb.x0) & (P[:, 0] < lb.x1) & (P[:, 1] > lb.y0) & (P[:, 1] < lb.y1)):
            raise RuntimeError("fig02 slide: the map legend covers points")
        return fig
    bottom = inv.transform(caps[1].get_window_extent(r))[0, 1]      # legend belongs to the map
    pos = ax_m.get_position()
    fig.legend(handles=legend_handles(ms_pt, ms_tiny, tiny_face="white", tiny_mew=0.8 if report or beamer else 1.0),
               loc="upper center", ncol=3, fontsize=fs["legend"], bbox_to_anchor=((pos.x0 + pos.x1) / 2, bottom - 0.01),
               handletextpad=0.3, columnspacing=1.0 if beamer else 1.6)
    return fig


def map_slide_figure(Y, labels, size=(2.9, 2.4)):
    """The multiscale map alone, all vector (no rasterized points), for the right half of a 16:9
    Beamer slide: panel title 9 pt, caption and legend 8 pt; legend in the empty gap between
    group A and group B (checked to cover no point)."""
    parent, sub, tiny = labels
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.11)
    draw_map(ax, Y, sub, tiny, parent, s_pt=1.3, s_tiny=7, circles=True, lw=0.35, rasterized=False)
    ax.set_title(rf"multiscale  ($K_s$ = {K_S}, $K_\ell$ = {K_L}, $\alpha$ = {FRACTION[SHOWN_ALPHA]})",
                 loc="left", fontsize=9, pad=3)
    ax.text(0.0, -0.025, "tiny groups kept · A and B separated", transform=ax.transAxes, ha="left", va="top",
            fontsize=8, color=MUTED)
    leg = ax.legend(handles=legend_handles(3, 4, tiny_face="white", tiny_mew=0.8), loc="center right",
                    fontsize=8, frameon=False, handletextpad=0.3, labelspacing=0.35, borderaxespad=0.3)
    fig.canvas.draw()
    lb = leg.get_window_extent(fig.canvas.get_renderer())
    P = ax.transData.transform(Y)
    if np.any((P[:, 0] > lb.x0) & (P[:, 0] < lb.x1) & (P[:, 1] > lb.y0) & (P[:, 1] < lb.y1)):
        raise RuntimeError("map slide: the legend covers points")
    return fig


def alpha_seeds_figure(maps, mets, labels, seeds=(0, 1, 2, 3)):
    parent, sub, tiny = labels
    fig, axes = plt.subplots(len(ALPHAS), len(seeds), figsize=(12, 9.6))
    for r, alpha in enumerate(ALPHAS):
        for c, seed in enumerate(seeds):
            ax = axes[r, c]
            draw_map(ax, maps[alpha][seed], sub, tiny, parent, s_pt=2.5, s_tiny=14, circles=True, lw=0.5)
            m = mets[alpha][seed]
            ax.text(0.0, -0.025, f"gap {m['gap_ratio_mean']:.2f} · mixing {round(6 * m['subcluster_mixing'])}/6",
                    transform=ax.transAxes, ha="left", va="top", fontsize=10.5, color=MUTED)
            if r == 0:
                ax.set_title(f"seed {seed}", loc="left", fontsize=13, pad=4)
            if c == 0:
                ax.text(-0.06, 0.5, rf"$\alpha$ = {FRACTION[alpha]}", transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=13, color=TEXT)
    fig.suptitle(rf"multiscale t-SNE ($K_s$ = {K_S}, $K_\ell$ = {K_L}), $\alpha$ = weight on the small scale",
                 x=0.04, ha="left", fontsize=15)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.91, bottom=0.07, wspace=0.05, hspace=0.16)
    fig.legend(handles=legend_handles(5, 6, tiny_face="white"), loc="lower center", ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.005))
    return fig


# --------------------------------------------------------------------------- #
def main():
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    parent, sub, tiny = labels
    print(f"n = {len(X)}, n_jobs = {N_JOBS}, K_s = {K_S}, K_l = {K_L}", flush=True)

    sanity = multiscale_sanity_check(X, K_S, K_L, n_jobs=N_JOBS)
    print(f"sanity check vs openTSNE Multiscale (alpha = 1/2): rel. Frobenius diff = "
          f"{sanity['rel_frobenius']:.4f}  (same neighbour set: {sanity['rel_frobenius_same_neighbours']:.2e})")

    maps, mets = run_all(X, labels)
    per_alpha = {}
    for alpha in ALPHAS:
        passes = {str(s): {k: bool(f(mets[alpha][s])) for k, f in WIN_RULE.items()} for s in SEEDS}
        n_pass = sum(all(v.values()) for v in passes.values())
        per_alpha[str(alpha)] = {"per_seed": {str(s): mets[alpha][s] for s in SEEDS},
                                 "criteria_per_seed": passes, "n_seeds_passing": n_pass,
                                 "wins": n_pass >= WIN_SEEDS}
    shown_wins = per_alpha[str(SHOWN_ALPHA)]["wins"]

    with open(OUT / "fig01_metrics.json") as f:
        f1 = json.load(f)
    fig01_cmp = {f"K{f1['K_small']}_seed0": f1["per_seed"]["0"]["small"],
                 f"K{f1['K_large']}_seed0": f1["per_seed"]["0"]["large"]}

    S = sketch_data(X, parent, sub, tiny)
    interleaved = [b["name"] for b in S["bands"] if not b["contiguous"]]
    result = {
        **_run_config(), "alphas": ALPHAS, "seeds": SEEDS, "n_jobs": N_JOBS,
        "win_rule": f"all of {list(WIN_RULE)} on >= {WIN_SEEDS} of {len(SEEDS)} seeds",
        "per_alpha": per_alpha,
        "shown": {"alpha": SHOWN_ALPHA, "seed": SHOWN_SEED, "alpha_wins": shown_wins,
                  "metrics": mets[SHOWN_ALPHA][SHOWN_SEED],
                  "note": "shown regardless of the win rule (no further tuning)"},
        "fig01_comparison": fig01_cmp,
        "sanity_check_vs_openTSNE_Multiscale": sanity,
        "sketch": {"point_index": S["i"], "tiny_cluster": S["tiny_cluster"], "host_subcluster": S["host_subcluster"],
                   "parent": S["parent"], "alpha": S["alpha"], "clip": CLIP,
                   "perplexity_check": S["perplexity_check"],
                   "bands": S["bands"],
                   "band_rule": ("ranks 1..n-1 by 50-D distance to the point; bands are contiguous; each "
                                 "boundary is the rank that misplaces the fewest points"
                                 + (f"; interleaved groups (band = where the majority lies): {interleaved}"
                                    if interleaved else "; no interleaving"))},
    }
    _save_json(result, OUT / "fig02_metrics.json")

    print(f"font: {style.FAMILY}")
    for name, report in [("fig02_multiscale", False), ("fig02_multiscale_report", True)]:
        fig = multiscale_figure(S, maps[SHOWN_ALPHA][SHOWN_SEED], labels, report=report)
        save(fig, OUT / name)
        plt.close(fig)
    if "--multiscale-only" in sys.argv:
        return
    fig = alpha_seeds_figure(maps, mets, labels)
    save(fig, OUT / "fig02_alpha_seeds")
    plt.close(fig)

    # summary ------------------------------------------------------------------
    cols = ("tiny_purity", "gap_ratio_mean", "parent_purity")
    print(f"\n{'alpha':>6} {'seed':>5} | {'tiny pur':>8} {'mean gap':>8} {'par pur':>8} {'mixing':>6} | pass")
    for alpha in ALPHAS:
        for s in SEEDS:
            m = mets[alpha][s]
            ok = all(per_alpha[str(alpha)]["criteria_per_seed"][str(s)].values())
            print(f"{alpha:>6} {s:>5} | " + " ".join(f"{m[c]:8.3f}" for c in cols)
                  + f" {round(6 * m['subcluster_mixing']):>4d}/6 | {'yes' if ok else 'no'}")
        pa = per_alpha[str(alpha)]
        print(f"{'':>12}  -> {pa['n_seeds_passing']}/5 seeds pass, wins = {pa['wins']}")
    for k, m in fig01_cmp.items():
        print(f"fig01 {k:>11} | " + " ".join(f"{m[c]:8.3f}" for c in cols)
              + f" {round(6 * m['subcluster_mixing']):>4d}/6")
    print("bands:", [(b["name"], b["band"], b["n_outside_band"]) for b in S["bands"]])
    print("sketch point:", S["i"], "perplexity check:", S["perplexity_check"])


if __name__ == "__main__":
    main()

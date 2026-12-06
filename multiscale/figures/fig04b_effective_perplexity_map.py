"""Fig. 04b — the 2-D map at the effective perplexity K_eff, next to the multiscale map.

K_eff = the median per-point perplexity of the alpha = 1/2 mixture (fig04_metrics.json, = 85).
t-SNE at perplexity K_eff exactly as the fig01 maps (openTSNE defaults, random init,
random_state = seed), seeds 0-4; runs cached in out/fig04_runs.json. The multiscale maps
(K_s = 10, K_l = 300, alpha = 1/2) come from fig02_runs.json.

Run from the repository root (after fig04_effective_perplexity):
    python -m multiscale.figures.fig04b_effective_perplexity_map
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from openTSNE import TSNE

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import fig02_multiscale as f2
from multiscale.figures.fig01_perplexity_dilemma import _run_config, _save_json, draw_map, legend_handles
from multiscale.figures.fig02_multiscale import FRACTION, K_L, K_S, SHOWN_ALPHA
from multiscale.figures.fig05_regularization_path import flags
from multiscale.figures.style import MUTED, plt, save
from multiscale.metrics import metrics

OUT = Path(__file__).resolve().parent / "out"
RUNS_FILE = OUT / "fig04_runs.json"
METRICS_FILE = OUT / "fig04_metrics.json"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
SEEDS = [0, 1, 2, 3, 4]
SHOWN_SEED = 0                     # as fig01 / fig02


def load_store():
    if RUNS_FILE.exists():
        store = json.load(open(RUNS_FILE))
        if store.get("config") == _run_config():
            return store
        print(f"{RUNS_FILE.name}: settings changed, starting afresh", flush=True)
    return {"config": _run_config(), "runs": {}}


def keff_maps(X, K):
    """t-SNE at perplexity K, seeds 0-4 (fig01 settings); each run saved as soon as it finishes."""
    store = load_store()
    maps = []
    for s in SEEDS:
        key = f"K{K}_seed{s}_random"
        if key not in store["runs"]:
            t0 = time.time()
            Y = TSNE(perplexity=K, initialization="random", random_state=s, n_jobs=N_JOBS).fit(X)
            store["runs"][key] = {"perplexity": K, "seed": s, "initialization": "random",
                                  "seconds": round(time.time() - t0, 1), "Y": np.round(np.asarray(Y), 4).tolist()}
            _save_json(store, RUNS_FILE)
            print(f"  {key}: {store['runs'][key]['seconds']} s", flush=True)
        maps.append(np.array(store["runs"][key]["Y"]))
    return maps


def summarise(per_seed):
    out = {f"n_{f}": int(sum(m[f] for m in per_seed.values())) for f in ("tiny_groups_kept", "AB_separated", "wins")}
    for k in ("tiny_purity", "gap_ratio_mean", "parent_purity", "subcluster_mixing"):
        out[f"{k}_mean"] = float(np.mean([m[k] for m in per_seed.values()]))
    return out


def per_seed_metrics(maps, labels):
    res = {}
    for s, Y in zip(SEEDS, maps):
        m = metrics(Y, *labels)
        m.update(flags(m))
        res[str(s)] = m
    return res


# --------------------------------------------------------------------------- #
def _legend_inside(fig, axes, Ys, handles, fontsize, margin_pt=3):
    """Put the group legend inside one of the maps, at the first spot (right map first) whose box,
    grown by margin_pt, covers no point and no tiny-group circle."""
    r = fig.canvas.get_renderer()
    locs = ["center right", "center", "center left", "lower right", "upper right", "lower left", "upper left",
            "lower center", "upper center"]
    for ax, Y in list(zip(axes, Ys))[::-1]:
        for loc in locs:
            leg = ax.legend(handles=handles, loc=loc, fontsize=fontsize, frameon=False, handletextpad=0.3,
                            labelspacing=0.35, borderaxespad=0.4)
            fig.canvas.draw()
            pad = margin_pt * fig.dpi / 72
            lb = leg.get_window_extent(r).expanded(1, 1)
            x0, y0, x1, y1 = lb.x0 - pad, lb.y0 - pad, lb.x1 + pad, lb.y1 + pad
            P = ax.transData.transform(Y)
            hit = np.any((P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1))
            circ = any(p.get_window_extent(r).overlaps(lb) for p in ax.patches)
            if not hit and not circ:
                return ax, loc
            leg.remove()
    raise RuntimeError("no free spot for the legend inside the maps")


def comparison_figure(Y_eff, Y_mix, K_eff):
    """16:9 Beamer slide, full text width (5.6 x 2.6 in): left t-SNE at K_eff, right multiscale
    (seed 0). Panel titles 9 pt, legend 8 pt inside a map (in empty space); all vector."""
    parent, sub, tiny = LABELS
    size, s_pt, s_tiny, lw, fs_t, fs_l, ms = (5.6, 2.6), 1.1, 7, 0.4, 9, 8, (3, 4)
    fig, axes = plt.subplots(1, 2, figsize=size)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.915, bottom=0.004, wspace=0.04)
    panels = [(axes[0], Y_eff, f"single perplexity (K = {K_eff})"),
              (axes[1], Y_mix, rf"multiscale ($K_s$ = {K_S}, $K_\ell$ = {K_L}, $\alpha$ = {FRACTION[SHOWN_ALPHA]})")]
    for ax, Y, title in panels:
        draw_map(ax, Y, sub, tiny, parent, s_pt=s_pt, s_tiny=s_tiny, circles=True, lw=lw, rasterized=False)
        ax.set_title(title, loc="left", fontsize=fs_t, pad=3)
    _legend_inside(fig, axes, [Y_eff, Y_mix], legend_handles(*ms, tiny_face="white", tiny_mew=0.8), fs_l)
    return fig


def seeds_figure(maps, per_seed, K_eff):
    parent, sub, tiny = LABELS
    fig, axes = plt.subplots(1, len(maps), figsize=(15, 3.9))
    for s, (ax, Y) in enumerate(zip(axes, maps)):
        draw_map(ax, Y, sub, tiny, parent, s_pt=3, s_tiny=16, circles=True, lw=0.5)
        ax.set_title(f"seed {s}", loc="left", fontsize=13, pad=4)
        m = per_seed[str(s)]
        ax.text(0.0, -0.03, f"gap {m['gap_ratio_mean']:.2f} · mixing {round(6 * m['subcluster_mixing'])}/6",
                transform=ax.transAxes, ha="left", va="top", fontsize=11, color=MUTED)
    fig.suptitle(f"single perplexity K = {K_eff} (the mixture's effective perplexity), random init",
                 x=0.01, ha="left", fontsize=15)
    fig.legend(handles=legend_handles(5, 6, tiny_face="white"), loc="lower center", ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.13, wspace=0.05)
    return fig


def _save_exact(fig, name):
    r = fig.canvas.get_renderer()
    bb, (w, h) = fig.get_tightbbox(r), fig.get_size_inches()
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > w + 0.005 or bb.y1 > h + 0.005:
        raise RuntimeError(f"{name}: drawn outside the {w} x {h} in figure: {bb}")
    with plt.rc_context({"savefig.bbox": "standard"}):
        save(fig, OUT / name)
    plt.close(fig)


def main():
    global LABELS
    X, *labels = make_two_groups_tiny()
    LABELS = labels
    d4 = json.load(open(METRICS_FILE))
    K_eff = d4["K_eff"]
    eff_maps = keff_maps(X, K_eff)
    st2 = f2._load_runs(f2._run_config())
    mix_maps = [np.array(st2["runs"][f"alpha{SHOWN_ALPHA}_seed{s}"]["Y"]) for s in SEEDS]

    eff_seed, mix_seed = per_seed_metrics(eff_maps, labels), per_seed_metrics(mix_maps, labels)
    d4["map_at_K_eff"] = {
        "tsne": "openTSNE defaults (as fig01), random init, random_state = seed; runs in fig04_runs.json",
        "K_eff": K_eff, "per_seed": eff_seed, **summarise(eff_seed),
        "multiscale_alpha_0.5_same_seeds": summarise(mix_seed),
        "win_rule": "tiny groups kept: tiny purity >= 0.8 and mean gap >= 1.8; A/B separated: parent "
                    "purity >= 0.98 and mixing 6/6 (as fig05)"}
    _save_json(d4, METRICS_FILE)
    m_eff, m_mix = d4["map_at_K_eff"], d4["map_at_K_eff"]["multiscale_alpha_0.5_same_seeds"]

    _save_exact(comparison_figure(eff_maps[SHOWN_SEED], mix_maps[SHOWN_SEED], K_eff),
                "fig04b_effective_perplexity_map_slide")
    fig = seeds_figure(eff_maps, eff_seed, K_eff)
    save(fig, OUT / "fig04b_effective_perplexity_seeds")
    plt.close(fig)

    print(f"K_eff = {K_eff}")
    print(f"{'seed':>4} | tiny pur   gap  par pur  mixing | tiny kept  A/B sep")
    for s, m in eff_seed.items():
        print(f"{s:>4} | {m['tiny_purity']:8.3f} {m['gap_ratio_mean']:5.2f} {m['parent_purity']:8.3f}  "
              f"{round(6 * m['subcluster_mixing'])}/6   | {m['tiny_groups_kept']!s:>9}  {m['AB_separated']}")
    for name, m in [(f"K = {K_eff}", m_eff), ("multiscale", m_mix)]:
        print(f"{name:>12}: tiny kept {m['n_tiny_groups_kept']}/5, A/B separated {m['n_AB_separated']}/5, "
              f"wins {m['n_wins']}/5; mean gap {m['gap_ratio_mean_mean']:.2f}, "
              f"mean mixing {6 * m['subcluster_mixing_mean']:.1f}/6")


if __name__ == "__main__":
    main()

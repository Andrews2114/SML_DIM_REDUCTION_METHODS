"""Fig. 06 — "pick two extreme scales, tune alpha": is multiscale easier to tune than one perplexity?

Single perplexity: K in {5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300} (openTSNE defaults, random init,
as fig01). Multiscale: rough "extreme" pairs K_s in {5, 10, 20} x K_l in {150, 300}, alpha (weight on the
SMALL scale) in {0.2, 0.35, 0.5, 0.65, 0.8, 0.9} (exact P_s, P_l, as fig02 / fig05). Seeds 0, 1, 2.
Cached runs are reused (fig01: K = 10, 300; fig02: 10 / 300 at alpha = 1/2; fig05: 10 / 300 at alpha =
0.2, 0.8, 0.9); new runs are cached in out/fig06_runs.json as they finish.

Per map: tiny purity, gap, parent purity, mixing, win flags (as fig05), R_NX AUC (log-weighted, as fig03)
and KL(P_K || Q) for K in {5, 10, 20, 150, 300} (for the balanced rule). A setting wins if >= 2 of 3 seeds
win. Label-free tuning: the seed-mean AUC maximiser over K, and over alpha per pair. Balanced rule (as
fig05) per pair on the seed-mean (C_s, C_l) path, ends = the single-scale maps K_l (alpha = 0) and K_s
(alpha = 1).

Run from the repository root:
    python -m multiscale.figures.fig06_tuning_robustness             # runs + metrics + figures
    python -m multiscale.figures.fig06_tuning_robustness --compute   # runs + metrics only
    python -m multiscale.figures.fig06_tuning_robustness --plot-only # figures from out/fig06_metrics.json
"""

import json
import os
import sys
import time
from inspect import signature
from pathlib import Path

import numpy as np
import openTSNE
from openTSNE import TSNE
from scipy.interpolate import PchipInterpolator

from multiscale.affinity import mix_affinities, perplexity_affinities
from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import fig01_perplexity_dilemma as f1
from multiscale.figures import fig02_multiscale as f2
from multiscale.figures import fig05_regularization_path as f5
from multiscale.figures.fig01_perplexity_dilemma import _save_json
from multiscale.figures.fig05_regularization_path import flags
from multiscale.metrics import kl_divergence, metrics, rank_matrix, rnx_curve, student_t_q

OUT = Path(__file__).resolve().parent / "out"
RUNS_FILE = OUT / "fig06_runs.json"
METRICS_FILE = OUT / "fig06_metrics.json"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
DATA_SEED = 0
SEEDS = [0, 1, 2]
WIN_SEEDS = 2                      # a setting wins if >= 2 of 3 seeds win
K_GRID = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300]
K_S_GRID = [5, 10, 20]
K_L_GRID = [150, 300]
PAIRS = [(ks, kl) for ks in K_S_GRID for kl in K_L_GRID]
ALPHAS = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9]
KL_K = sorted(set(K_S_GRID + K_L_GRID))
DENSE_N = 100001                   # continuous balanced rule: alpha grid step 1e-5


# --------------------------------------------------------------------------- #
# runs
# --------------------------------------------------------------------------- #
def run_config():
    data_params = {k: v.default for k, v in signature(make_two_groups_tiny).parameters.items()}
    return {"data_params": data_params, "openTSNE": openTSNE.__version__,
            "single": "TSNE(perplexity=K, initialization='random', random_state=seed, n_jobs) (as fig01)",
            "multiscale": "alpha * P_s + (1 - alpha) * P_l, PerplexityBasedNN(method='exact').P, "
                          "TSNE(random_state=seed, n_jobs).fit(affinities=..., initialization='random') "
                          "(as fig02 / fig05)"}


def load_store():
    if RUNS_FILE.exists():
        store = json.load(open(RUNS_FILE))
        if store.get("config") == run_config():
            return store
        print(f"{RUNS_FILE.name}: settings changed, starting afresh", flush=True)
    return {"config": run_config(), "runs": {}}


_P = {}


def P_of(X, K):
    """Joint affinities at perplexity K (exact neighbours, deterministic), built once."""
    if K not in _P:
        _P[K] = perplexity_affinities(X, K, n_jobs=N_JOBS)
    return _P[K]


def _cached(store, key, fit, **meta):
    if key not in store["runs"]:
        t0 = time.time()
        Y = np.round(np.asarray(fit()), 4)
        store["runs"][key] = {**meta, "seconds": round(time.time() - t0, 1), "Y": Y.tolist()}
        _save_json(store, RUNS_FILE)
        print(f"  {key}: {store['runs'][key]['seconds']} s", flush=True)
    return np.array(store["runs"][key]["Y"])


def all_maps(X):
    """single[K] = [Y per seed], multi[(K_s, K_l)][alpha] = [Y per seed], and the source of each."""
    store = load_store()
    st1 = f1._load_runs(f1._run_config())
    st2 = f2._load_runs(f2._run_config())
    st5 = f5.load_store()
    single, multi, source = {}, {}, {}
    for K in K_GRID:
        single[K] = []
        for s in SEEDS:
            k1 = f"K{K}_seed{s}_random"
            if k1 in st1["runs"]:
                single[K].append(np.array(st1["runs"][k1]["Y"]))
                source[f"K{K}"] = "fig01_runs.json"
                continue
            single[K].append(_cached(store, f"K{K}_seed{s}",
                                     lambda K=K, s=s: TSNE(perplexity=K, initialization="random", random_state=s,
                                                           n_jobs=N_JOBS).fit(X),
                                     kind="single", perplexity=K, seed=s))
            source[f"K{K}"] = "fig06_runs.json"
    for ks, kl in PAIRS:
        multi[(ks, kl)] = {}
        for a in ALPHAS:
            multi[(ks, kl)][a] = []
            for s in SEEDS:
                if (ks, kl) == (f2.K_S, f2.K_L) and f"alpha{a}_seed{s}" in st2["runs"]:
                    multi[(ks, kl)][a].append(np.array(st2["runs"][f"alpha{a}_seed{s}"]["Y"]))
                    source[f"{ks}/{kl} alpha{a}"] = "fig02_runs.json"
                    continue
                if (ks, kl) == (f5.K_S, f5.K_L) and f"alpha{a}_seed{s}" in st5["runs"]:
                    multi[(ks, kl)][a].append(np.array(st5["runs"][f"alpha{a}_seed{s}"]["Y"]))
                    source[f"{ks}/{kl} alpha{a}"] = "fig05_runs.json"
                    continue

                def fit(ks=ks, kl=kl, a=a, s=s):
                    return TSNE(n_jobs=N_JOBS, random_state=s).fit(
                        affinities=mix_affinities(P_of(X, ks), P_of(X, kl), a), initialization="random")
                multi[(ks, kl)][a].append(_cached(store, f"Ks{ks}_Kl{kl}_alpha{a}_seed{s}", fit, kind="multiscale",
                                                  K_s=ks, K_l=kl, alpha=a, seed=s))
                source[f"{ks}/{kl} alpha{a}"] = "fig06_runs.json"
    return single, multi, source


# --------------------------------------------------------------------------- #
# metrics and analysis
# --------------------------------------------------------------------------- #
def map_metrics(X, Y, labels, R_high):
    m = metrics(Y, *labels)
    m.update(flags(m))
    m["auc"] = rnx_curve(R_high, Y)[1]
    Q = student_t_q(Y)
    m["KL"] = {str(K): kl_divergence(P_of(X, K), Q) for K in KL_K}
    return m


def summarise(per_seed):
    out = {f"{k}_mean": float(np.mean([m[k] for m in per_seed])) for k in
           ("auc", "tiny_purity", "gap_ratio_mean", "parent_purity", "subcluster_mixing")}
    out["KL_mean"] = {str(K): float(np.mean([m["KL"][str(K)] for m in per_seed])) for K in KL_K}
    for f in ("tiny_groups_kept", "AB_separated", "wins"):
        out[f"n_{f}"] = int(sum(m[f] for m in per_seed))
    out["wins"] = out["n_wins"] >= WIN_SEEDS
    out["per_seed"] = {str(s): m for s, m in zip(SEEDS, per_seed)}
    return out


def balanced(pair_rows, single_rows, ks, kl):
    """Balanced rule (as fig05) on the seed-mean (C_s, C_l) path of one pair; ends = single K_l, K_s."""
    path = [(0.0, single_rows[str(kl)])] + [(a, pair_rows[str(a)]) for a in ALPHAS] + [(1.0, single_rows[str(ks)])]
    a = np.array([p[0] for p in path])
    Cs = np.array([p[1]["KL_mean"][str(ks)] for p in path])
    Cl = np.array([p[1]["KL_mean"][str(kl)] for p in path])
    wins = [p[1]["wins"] for p in path]
    cs = (Cs - Cs[-1]) / (Cs[0] - Cs[-1])
    cl = (Cl - Cl[0]) / (Cl[-1] - Cl[0])
    d = np.sqrt(cs ** 2 + cl ** 2)
    i = int(d.argmin())
    # continuous version (as fig05): PCHIP in alpha, optimum on a dense grid
    f_s, f_l = PchipInterpolator(a, Cs), PchipInterpolator(a, Cl)
    aa = np.linspace(0, 1, DENSE_N)
    dd = np.sqrt(((f_s(aa) - Cs[-1]) / (Cs[0] - Cs[-1])) ** 2 + ((f_l(aa) - Cl[0]) / (Cl[-1] - Cl[0])) ** 2)
    a_star = float(aa[dd.argmin()])
    lo, hi = int(np.flatnonzero(a <= a_star).max()), int(np.flatnonzero(a >= a_star).min())
    return {"alpha": float(a[i]), "wins": bool(wins[i]), "criterion": float(d[i]),
            "criterion_per_alpha": {str(float(x)): float(y) for x, y in zip(a, d)},
            "c_s": dict(zip(map(str, a.tolist()), cs.tolist())), "c_l": dict(zip(map(str, a.tolist()), cl.tolist())),
            "C_s_monotone_decreasing": bool(np.all(np.diff(Cs) < 0)),
            "C_l_monotone_increasing": bool(np.all(np.diff(Cl) > 0)),
            "continuous": {"alpha_star": round(a_star, 5),
                           "bracketing_grid": [{"alpha": float(a[j]), "wins": bool(wins[j])} for j in (lo, hi)]}}


def compute():
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    single, multi, source = all_maps(X)
    R_high = rank_matrix(X)
    print("metrics ...", flush=True)
    single_rows = {str(K): summarise([map_metrics(X, Y, labels, R_high) for Y in single[K]]) for K in K_GRID}
    pair_rows = {f"{ks}/{kl}": {str(a): summarise([map_metrics(X, Y, labels, R_high) for Y in multi[(ks, kl)][a]])
                                for a in ALPHAS} for ks, kl in PAIRS}

    # a. single K
    win_K = [K for K in K_GRID if single_rows[str(K)]["wins"]]
    K_star = max(K_GRID, key=lambda K: single_rows[str(K)]["auc_mean"])
    analysis = {"single": {"winning_K": win_K, "n_win": len(win_K), "n_grid": len(K_GRID),
                           "fraction": len(win_K) / len(K_GRID), "K_star_max_auc": K_star,
                           "K_star_wins": single_rows[str(K_star)]["wins"]}}
    # b-d. pairs
    pairs = {}
    for ks, kl in PAIRS:
        rows = pair_rows[f"{ks}/{kl}"]
        win_a = [a for a in ALPHAS if rows[str(a)]["wins"]]
        a_star = max(ALPHAS, key=lambda a: rows[str(a)]["auc_mean"])
        pairs[f"{ks}/{kl}"] = {"K_s": ks, "K_l": kl, "winning_alpha": win_a, "n_win": len(win_a),
                               "fraction": len(win_a) / len(ALPHAS), "alpha_star_max_auc": a_star,
                               "alpha_star_wins": rows[str(a_star)]["wins"],
                               "balanced": balanced(rows, single_rows, ks, kl)}
    n_pair_wins = sum(p["n_win"] for p in pairs.values())
    analysis["pairs"] = pairs
    analysis["multiscale_overall"] = {
        "n_win": n_pair_wins, "n_grid": len(PAIRS) * len(ALPHAS), "fraction": n_pair_wins / (len(PAIRS) * len(ALPHAS)),
        "n_pairs_alpha_star_wins": sum(p["alpha_star_wins"] for p in pairs.values()),
        "n_pairs_balanced_wins": sum(p["balanced"]["wins"] for p in pairs.values()),
        "n_pairs": len(PAIRS)}
    data = {"win_rule": "per map: tiny purity >= 0.8 and mean gap >= 1.8 (tiny groups kept) and parent purity "
                        f">= 0.98 and mixing 6/6 (A/B separated); a setting wins if >= {WIN_SEEDS}/{len(SEEDS)} "
                        "seeds win",
            "alpha": "weight on the SMALL scale: P = alpha P_s + (1 - alpha) P_l",
            "auc": "R_NX AUC, log-weighted (sum_k R_NX(k)/k / sum_k 1/k), as fig03",
            "label_free_rule": "argmax over the grid of the seed-mean AUC",
            "balanced_rule": "as fig05: on the seed-mean (C_s, C_l) = (KL(P_Ks||Q), KL(P_Kl||Q)) path "
                             "alpha in {0, grid, 1}, ends alpha = 0 -> single-perplexity map K_l and alpha = 1 -> "
                             "single-perplexity map K_s; c = losses normalised by the ends; minimise "
                             "sqrt(c_s^2 + c_l^2) over the grid; continuous: PCHIP in alpha, dense grid",
            "seeds": SEEDS, "K_grid": K_GRID, "pairs": [f"{ks}/{kl}" for ks, kl in PAIRS], "alpha_grid": ALPHAS,
            "sources": source, "single": single_rows, "multiscale": pair_rows, "analysis": analysis}
    _save_json(data, METRICS_FILE)
    return data


def print_tables(d):
    print(f"\n{'K':>5} | {'AUC':>6} {'tinypur':>7} {'gap':>5} {'parpur':>6} {'mix':>5} | kept  A/B  wins")
    for K in d["K_grid"]:
        r = d["single"][str(K)]
        print(f"{K:>5} | {r['auc_mean']:6.4f} {r['tiny_purity_mean']:7.3f} {r['gap_ratio_mean_mean']:5.2f} "
              f"{r['parent_purity_mean']:6.3f} {6 * r['subcluster_mixing_mean']:4.1f}/6 | {r['n_tiny_groups_kept']}/3"
              f"  {r['n_AB_separated']}/3  {r['n_wins']}/3{' WIN' if r['wins'] else ''}")
    for pair in d["pairs"]:
        print(f"\n{pair}: {'alpha':>5} | {'AUC':>6} {'tinypur':>7} {'gap':>5} {'parpur':>6} {'mix':>5} | kept  A/B  wins")
        for a in d["alpha_grid"]:
            r = d["multiscale"][pair][str(a)]
            print(f"{'':>{len(pair) + 2}}{a:>5} | {r['auc_mean']:6.4f} {r['tiny_purity_mean']:7.3f} "
                  f"{r['gap_ratio_mean_mean']:5.2f} {r['parent_purity_mean']:6.3f} {6 * r['subcluster_mixing_mean']:4.1f}/6"
                  f" | {r['n_tiny_groups_kept']}/3  {r['n_AB_separated']}/3  {r['n_wins']}/3{' WIN' if r['wins'] else ''}")
    a = d["analysis"]
    s = a["single"]
    print(f"\nsingle K: wins at {s['winning_K']} ({s['n_win']}/{s['n_grid']}); K* = {s['K_star_max_auc']} "
          f"wins: {s['K_star_wins']}")
    for pair, p in a["pairs"].items():
        b = p["balanced"]
        print(f"{pair:>7}: wins at alpha {p['winning_alpha']} ({p['n_win']}/6); alpha* = {p['alpha_star_max_auc']} "
              f"wins: {p['alpha_star_wins']}; balanced alpha = {b['alpha']} wins: {b['wins']} (continuous "
              f"{b['continuous']['alpha_star']:.3f}, between " +
              ", ".join(f"{g['alpha']} ({'win' if g['wins'] else 'no'})" for g in b["continuous"]["bracketing_grid"])
              + f"); C_s/C_l monotone: {b['C_s_monotone_decreasing']}/{b['C_l_monotone_increasing']}")
    m = a["multiscale_overall"]
    print(f"multiscale: wins on {m['n_win']}/{m['n_grid']}; alpha* wins for {m['n_pairs_alpha_star_wins']}/6 pairs; "
          f"balanced wins for {m['n_pairs_balanced_wins']}/6 pairs")


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
# all lengths in inches; fonts in pt
SLIDE = dict(size=(5.4, 2.4), title=9, tick=8, label=8, caption=8, key=8, ms=4.6, tri=4.2, lw=1.0,
             left=0.50, split=2.42, right_x0=3.30, right=0.06, top=0.25, bottom=0.50, strip_h=0.17, strip_gap=0.07,
             caption_y=0.02)
REPORT = dict(size=(6.3, 2.6), title=9, tick=8, label=8, caption=8, key=8, ms=4.8, tri=4.4, lw=1.0,
              left=0.52, split=2.85, right_x0=3.80, right=0.06, top=0.25, bottom=0.50, strip_h=0.18,
              strip_gap=0.07, caption_y=0.02)
INK = "#2a2a2a"
CURVE = "#4a4a4a"


def _alpha_tick(a):
    return f"{a:g}"


def _win_marker(ax, x, y, win, L, **kw):
    ax.plot([x], [y], "o", ms=L["ms"], mew=0.8, mec=INK, mfc=INK if win else "white", clip_on=False, **kw)


def _triangle(ax, x, y, L, dy_pt):
    """Small downward triangle dy_pt points above (x, y)."""
    from matplotlib.transforms import offset_copy
    tr = offset_copy(ax.transData, fig=ax.figure, x=0, y=dy_pt, units="points")
    ax.plot([x], [y], "v", ms=L["tri"], mew=0, color=INK, transform=tr, clip_on=False)


def figure(d, L):
    from multiscale.figures.style import MUTED, meaningful_grid, plt
    W, H = L["size"]
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda v: v / W), (lambda v: v / H)
    a = d["analysis"]

    # ---- left: one perplexity ------------------------------------------------
    x0, x1 = L["left"], L["split"]
    strip_y0 = L["bottom"]
    auc_y0 = strip_y0 + L["strip_h"] + L["strip_gap"]
    ax = fig.add_axes([fx(x0), fy(auc_y0), fx(x1 - x0), fy(H - L["top"] - auc_y0)])
    st = fig.add_axes([fx(x0), fy(strip_y0), fx(x1 - x0), fy(L["strip_h"])], sharex=ax)
    K = np.array(d["K_grid"])
    auc = np.array([d["single"][str(k)]["auc_mean"] for k in K])
    ax.plot(K, auc, "-", color=CURVE, lw=L["lw"])
    ax.plot(K, auc, "o", ms=2.2, color=CURVE, mew=0)
    ax.set_xscale("log")
    ax.set_xlim(K[0] / 1.18, K[-1] * 1.18)
    meaningful_grid(ax)
    ax.grid(False, axis="x")
    ax.set_ylabel(r"$R_{NX}$ AUC", fontsize=L["label"], labelpad=2)
    ax.tick_params(labelsize=L["tick"], length=2.5, pad=1.5)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ks = a["single"]["K_star_max_auc"]
    _triangle(ax, ks, d["single"][str(ks)]["auc_mean"], L, dy_pt=L["tri"] * 0.9 + 1.5)

    for k in K:
        _win_marker(st, k, 0, d["single"][str(k)]["wins"], L)
    st.set_ylim(-1, 1)
    st.set_yticks([0], ["wins"])
    for side in ("left", "top", "right"):
        st.spines[side].set_visible(False)
    st.tick_params(axis="y", length=0, labelsize=L["tick"], pad=3)
    major = [5, 10, 20, 50, 100, 300]
    st.set_xticks(major, [str(m) for m in major])
    st.set_xticks([k for k in K if k not in major], minor=True)
    st.tick_params(axis="x", which="both", labelsize=L["tick"], length=2.5, pad=1.5)
    st.tick_params(axis="x", which="minor", length=1.6, labelbottom=False)
    st.set_xlabel("perplexity K", fontsize=L["label"], labelpad=1.5)

    # ---- right: two extremes + alpha -----------------------------------------
    gx0, gx1 = L["right_x0"], W - L["right"]
    g = fig.add_axes([fx(gx0), fy(strip_y0), fx(gx1 - gx0), fy(H - L["top"] - strip_y0)])
    pairs, alphas = d["pairs"], d["alpha_grid"]
    for r, pair in enumerate(pairs):
        p = a["pairs"][pair]
        for c, al in enumerate(alphas):
            _win_marker(g, c, r, d["multiscale"][pair][str(al)]["wins"], L)
        _triangle(g, alphas.index(p["alpha_star_max_auc"]), r, L, dy_pt=L["ms"] / 2 + L["tri"] / 2 + 1.2)
    g.set_xlim(-0.5, len(alphas) - 0.5)
    g.set_ylim(len(pairs) - 0.45, -0.75)                 # first pair on top; room for the triangles
    g.set_xticks(range(len(alphas)), [_alpha_tick(al) for al in alphas])
    g.set_yticks(range(len(pairs)), [p.replace("/", " / ") for p in pairs])
    for side in ("left", "top", "right", "bottom"):
        g.spines[side].set_visible(False)
    g.tick_params(length=0, labelsize=L["tick"], pad=2)
    g.set_xlabel(r"$\alpha$ (weight on $K_s$)", fontsize=L["label"], labelpad=1.5)
    g.set_ylabel(r"$K_s$ / $K_\ell$", fontsize=L["label"], labelpad=3)

    # ---- titles and captions, flush with each panel's left edge (y label included) ------------
    s, m = a["single"], a["multiscale_overall"]
    r = fig.canvas.get_renderer()
    for axs, title, cap in [((ax, st), "one perplexity", f"wins on {s['n_win']}/{s['n_grid']} of the grid"),
                            ((g,), r"two extremes + $\alpha$", f"wins on {m['n_win']}/{m['n_grid']} of the grid")]:
        left = min(a_.get_tightbbox(r).x0 for a_ in axs) / fig.dpi / W
        fig.text(left, 1 - fy(0.04), title, fontsize=L["title"], ha="left", va="top")
        fig.text(left, fy(L["caption_y"]), cap, fontsize=L["caption"], color=MUTED, ha="left", va="bottom")
    return fig, (ax, st, g)


def add_key(fig, axes, L, margin_pt=3):
    """Marker key inside the AUC panel (filled = wins, open = does not, triangle = max AUC), at the first
    spot whose box, grown by margin_pt, keeps clear of the AUC curve (sampled densely) and the triangle."""
    from matplotlib.lines import Line2D
    ax = axes[0]
    h = [Line2D([], [], ls="", marker="o", ms=L["ms"], mew=0.8, mec=INK, mfc=INK, label="wins"),
         Line2D([], [], ls="", marker="o", ms=L["ms"], mew=0.8, mec=INK, mfc="white", label="does not"),
         Line2D([], [], ls="", marker="v", ms=L["tri"], mew=0, color=INK, label="max AUC")]
    r = fig.canvas.get_renderer()
    pts = []
    for ln in ax.get_lines():
        xy = ln.get_transform().transform(np.column_stack(ln.get_data()))
        for p0, p1 in zip(xy[:-1], xy[1:]):
            pts.append(p0 + np.linspace(0, 1, 50)[:, None] * (p1 - p0))
        pts.append(xy)
    pts = np.vstack(pts)
    pad = margin_pt * fig.dpi / 72
    for loc in ["lower right", "lower left", "upper right", "upper left", "lower center", "center right",
                "center left", "upper center", "center"]:
        leg = ax.legend(handles=h, loc=loc, fontsize=L["key"], frameon=False, handletextpad=0.2,
                        labelspacing=0.3, borderaxespad=0.3, handlelength=1.0)
        fig.canvas.draw()
        b = leg.get_window_extent(r)
        if not np.any((pts[:, 0] > b.x0 - pad) & (pts[:, 0] < b.x1 + pad) &
                      (pts[:, 1] > b.y0 - pad) & (pts[:, 1] < b.y1 + pad)):
            return leg
        leg.remove()
    raise RuntimeError("no free spot for the key in the AUC panel")


def _texts(fig):
    """Visible, non-empty texts that are drawn (tick labels outside the view limits are not)."""
    from matplotlib.text import Text
    every, drawn = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.majorTicks + axis.minorTicks:
                every.update((id(t.label1), id(t.label2)))
            if ax.axison:                                   # axis("off"): no tick labels drawn
                for t in axis._update_ticks():
                    drawn.update((id(t.label1), id(t.label2)))
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
            and (id(t) not in every or id(t) in drawn)]


def check(fig, name, min_pt=7.5):
    """Inside the page, no text below min_pt, no two texts overlapping."""
    r = fig.canvas.get_renderer()
    fig.canvas.draw()
    bb, (w, h) = fig.get_tightbbox(r), fig.get_size_inches()
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > w + 0.005 or bb.y1 > h + 0.005:
        raise RuntimeError(f"{name}: drawn outside the {w} x {h} in page: {bb}")
    small = [t.get_text() for t in _texts(fig) if t.get_fontsize() < min_pt]
    if small:
        raise RuntimeError(f"{name}: text below {min_pt} pt: {small}")
    ext = [(t.get_text(), t.get_window_extent(r)) for t in _texts(fig)]
    clash = [(a_, b_) for i, (a_, ea) in enumerate(ext) for b_, eb in ext[i + 1:] if ea.overlaps(eb)]
    if clash:
        raise RuntimeError(f"{name}: overlapping texts: {clash}")


def make_figures(d):
    from multiscale.figures.style import plt, save
    for L, name in [(SLIDE, "fig06_tuning_robustness_slide"), (REPORT, "fig06_tuning_robustness_report")]:
        fig, axes = figure(d, L)
        add_key(fig, axes, L)
        check(fig, name, min_pt=7.5)
        with plt.rc_context({"savefig.bbox": "standard"}):
            save(fig, OUT / name)
        plt.close(fig)
        print(f"{name}: {L['size'][0]} x {L['size'][1]} in")



def main():
    if "--plot-only" in sys.argv:
        d = json.load(open(METRICS_FILE))
    else:
        d = compute()
        print_tables(d)
    if "--compute" in sys.argv:
        return
    make_figures(d)


if __name__ == "__main__":
    main()

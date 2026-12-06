"""Fig. 04 — a mixture acts like one perplexity with a different shape (affinity heatmaps).

Same data as fig01/fig02 (make_two_groups_tiny defaults, n = 932). Exact dense conditional rows
(binary search on every sigma_i, all n - 1 neighbours; no kNN truncation, so all matrices are
comparable):

    p^s_{j|i} (perplexity K_s = 10),  p^l_{j|i} (perplexity K_l = 300),
    pbar_{j|i} = alpha p^s_{j|i} + (1 - alpha) p^l_{j|i}       (alpha = 1/2, weight on the SMALL scale).

Per-point size of the mixture: Perp_i = exp(H(pbar_{.|i})) = K_s^alpha K_l^(1-alpha) e^{JS_i},
JS_i = H(pbar_i) - alpha H(p^s_i) - (1 - alpha) H(p^l_i) in [0, H(alpha)] (so e^{JS_i} in [1, 2]).
Effective perplexity K_eff = median_i Perp_i (rounded); single-scale rows p^eff_{j|i} at K_eff.
Symmetrised p_ij = (p_{j|i} + p_{i|j}) / (2n): P_mix (= alpha P_s + (1 - alpha) P_l) and P_eff.

Figure (16:9 Beamer slide, 5.6 x 2.6 in): log10 P_mix | log10 P_eff | log10(P_mix / P_eff), rows and
columns in block order A1 A2 A3 B1 B2 B3, each tiny group right after its host subcluster.

Run from the repository root:
    python -m multiscale.figures.fig04_effective_perplexity
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from multiscale.affinity import conditional_row
from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures.fig01_perplexity_dilemma import _save_json
from multiscale.figures.style import MUTED, TEXT, plt, save

OUT = Path(__file__).resolve().parent / "out"
METRICS_FILE = OUT / "fig04_metrics.json"
K_S, K_L, ALPHA = 10, 300, 0.5
FLOOR = 1e-9            # colour floor of the two affinity panels
RATIO_MIN_P = 1e-12     # ratio limits use entries where both matrices exceed this
SUB_NAMES = ["A1", "A2", "A3", "B1", "B2", "B3"]
# diverging map for the ratio: blue = mixture lighter, neutral grey at 0, orange = mixture heavier
RATIO_CMAP = LinearSegmentedColormap.from_list("lighter_heavier", ["#1f4e9c", "#7fa3d6", "#dcdcdc",
                                                                   "#eba16b", "#a8471c"])
RATIO_CMAP.set_bad("#dcdcdc")


# --------------------------------------------------------------------------- #
# affinities
# --------------------------------------------------------------------------- #
def conditional_matrix(D2, K):
    """Dense n x n matrix of exact conditional rows p_{j|i} (zero diagonal) at perplexity K."""
    n = len(D2)
    P = np.zeros((n, n))
    for i in range(n):
        others = np.delete(np.arange(n), i)
        P[i, others] = conditional_row(D2[i, others], K)
    return P


def row_entropy(P):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(P > 0, P * np.log(P), 0.0), axis=1)


def symmetrise(P_cond):
    return (P_cond + P_cond.T) / (2 * len(P_cond))


def block_order(parent, sub, tiny, X):
    """Point order A1 A2 A3 B1 B2 B3, each tiny group right after its host subcluster (the
    subcluster with the nearest centroid). Returns order, block bounds and the host of each tiny group."""
    cents = np.array([X[sub == s].mean(0) for s in range(6)])
    host = {t: int(np.argmin(np.linalg.norm(cents - X[tiny == t].mean(0), axis=1))) for t in range(tiny.max() + 1)}
    order, blocks = [], []
    for s in range(6):
        start = len(order)
        order += list(np.flatnonzero(sub == s))
        centre = (start + len(order) - 1) / 2
        for t in sorted(t for t, h in host.items() if h == s):
            order += list(np.flatnonzero(tiny == t))
        blocks.append({"name": SUB_NAMES[s], "start": start, "end": len(order), "centre": centre})
    return np.array(order), blocks, host


def pair_categories(parent, sub, tiny, host):
    """n x n category of each pair (i, j), i != j, relative to i:
    0 own tiny group, 1 tiny group <-> its host subcluster, 2 own subcluster,
    3 rest of own group, 4 other group; -1 on the diagonal."""
    unit = np.where(tiny >= 0, 6 + tiny, sub)                       # subcluster or tiny group id
    home = np.where(tiny >= 0, np.vectorize(lambda t: host.get(t, -1))(tiny), sub)   # host subcluster
    same_unit = unit[:, None] == unit[None, :]
    is_tiny = tiny >= 0
    C = np.full((len(unit), len(unit)), 3)
    C[parent[:, None] != parent[None, :]] = 4
    tiny_host = (is_tiny[:, None] ^ is_tiny[None, :]) & (home[:, None] == home[None, :])
    C[tiny_host] = 1
    C[same_unit & ~is_tiny[:, None]] = 2
    C[same_unit & is_tiny[:, None]] = 0
    np.fill_diagonal(C, -1)
    return C


CATEGORY_NAMES = ["own tiny group", "tiny group <-> host subcluster", "own subcluster", "rest of own group",
                  "other group"]


def compute():
    X, parent, sub, tiny = make_two_groups_tiny()
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    Ps_c, Pl_c = conditional_matrix(D2, K_S), conditional_matrix(D2, K_L)
    Pm_c = ALPHA * Ps_c + (1 - ALPHA) * Pl_c
    H_s, H_l, H_m = row_entropy(Ps_c), row_entropy(Pl_c), row_entropy(Pm_c)
    perp = np.exp(H_m)
    geo = K_S ** ALPHA * K_L ** (1 - ALPHA)
    js = H_m - ALPHA * H_s - (1 - ALPHA) * H_l
    K_eff = int(round(float(np.median(perp))))
    Pe_c = conditional_matrix(D2, K_eff)

    P_mix, P_eff = symmetrise(Pm_c), symmetrise(Pe_c)
    P_s, P_l = symmetrise(Ps_c), symmetrise(Pl_c)
    mix_identity = float(np.abs(P_mix - (ALPHA * P_s + (1 - ALPHA) * P_l)).max())

    order, blocks, host = block_order(parent, sub, tiny, X)
    C = pair_categories(parent, sub, tiny, host)
    both = (P_mix > RATIO_MIN_P) & (P_eff > RATIO_MIN_P)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(P_mix) - np.log10(P_eff)
    blocks_out = {}
    for c, name in enumerate(CATEGORY_NAMES):
        m = C == c
        mb = m & both
        blocks_out[name] = {
            "n_pairs": int(m.sum()),
            "mass_mix": float(P_mix[m].sum()), "mass_eff": float(P_eff[m].sum()),
            "mass_ratio_mix_over_eff": float(P_mix[m].sum() / P_eff[m].sum()),
            "mean_log10_ratio": float(log_ratio[mb].mean()) if mb.any() else None,
            "median_log10_ratio": float(np.median(log_ratio[mb])) if mb.any() else None,
            "n_pairs_with_both_gt_1e-12": int(mb.sum())}
    lim = float(np.percentile(np.abs(log_ratio[both]), 99))
    by_tiny = {"tiny points": perp[tiny >= 0], "subcluster points": perp[tiny < 0]}
    data = {
        "setting": {"K_s": K_S, "K_l": K_L, "alpha": ALPHA, "alpha_is": "weight on the SMALL scale",
                    "n": int(len(X)), "affinities": "exact dense conditional rows over all n - 1 neighbours "
                                                    "(binary search on each sigma_i, |H - log K| < 1e-10)"},
        "Perp_i": {"definition": "exp(H(pbar_{.|i})), pbar = alpha p^s + (1 - alpha) p^l, natural log",
                   "median": float(np.median(perp)), "min": float(perp.min()), "max": float(perp.max()),
                   "mean": float(perp.mean()),
                   **{f"median_{k.replace(' ', '_')}": float(np.median(v)) for k, v in by_tiny.items()}},
        "K_s^alpha_K_l^(1-alpha)": geo,
        "mean_Perp_i_over_geometric": float(np.mean(perp / geo)),
        "mean_exp_JS_i": float(np.mean(np.exp(js))),
        "exp_JS_i_min_max": [float(np.exp(js).min()), float(np.exp(js).max())],
        "identity_check_max_abs(Perp_i/geo - e^JS_i)": float(np.abs(perp / geo - np.exp(js)).max()),
        "K_eff": K_eff, "K_eff_rule": "median of Perp_i, rounded",
        "P_mix_equals_alpha_Ps_plus_(1-alpha)_Pl_max_abs_diff": mix_identity,
        "ratio_colour_limit_log10": lim,
        "ratio_colour_limit_rule": f"99th percentile of |log10(P_mix/P_eff)| over pairs with both > {RATIO_MIN_P}",
        "ratio_panel_masking": f"pairs with both P_mix and P_eff < {FLOOR} (the colour floor of panels 1-2) shown "
                               "neutral grey; other values clipped to the limits",
        "block_order": [b["name"] for b in blocks], "tiny_group_hosts": {str(t): SUB_NAMES[h] for t, h in host.items()},
        "pair_categories": "relative to point i: own tiny group (i, j in the same tiny group); tiny group <-> "
                           "host subcluster (one in a tiny group, the other in its host subcluster); own "
                           "subcluster (both in the same subcluster); rest of own group (same parent "
                           "otherwise); other group (different parent)",
        "ratio_by_block": blocks_out,
    }
    # keep sections written by other scripts (fig04b adds "map_at_K_eff")
    old = json.load(open(METRICS_FILE)) if METRICS_FILE.exists() else {}
    _save_json({**{k: v for k, v in old.items() if k not in data}, **data}, METRICS_FILE)
    return data, P_mix, P_eff, log_ratio, both, order, blocks


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
# 16:9 Beamer slide, full text width: ticks / captions 8 pt, panel titles 9 pt. Colour bars run
# horizontally under the panels, so the three heatmaps get the whole width.
SLIDE = dict(size=(5.6, 2.6), title=9, tick=8, cbar=8, sep=0.35, sep_ab=1.0,
             left=0.24, right=0.03, top=0.2, gap12=0.06, gap23=0.2,
             cb_h=0.07, cb_gap=0.2, cb_frac12=0.55, cb_frac3=0.46)


def _layout(fs):
    """Axes rectangles (figure fraction): 3 square heatmaps in a row; colour bar 1 centred under
    panels 1-2, colour bar 2 under panel 3 (short, with room for the end labels at its sides)."""
    W, H = fs["size"]
    S = (W - fs["left"] - fs["right"] - fs["gap12"] - fs["gap23"]) / 3
    y = H - fs["top"] - S
    frac = lambda x0, y0, w, h: [x0 / W, y0 / H, w / W, h / H]
    x1, x2 = fs["left"], fs["left"] + S + fs["gap12"]
    x3 = x2 + S + fs["gap23"]
    y_cb = y - fs["cb_gap"] - fs["cb_h"]
    w12 = 2 * S + fs["gap12"]
    w_cb1, w_cb2 = fs["cb_frac12"] * w12, fs["cb_frac3"] * S
    return (frac(x1, y, S, S), frac(x2, y, S, S), frac(x3, y, S, S),
            frac(x1 + (w12 - w_cb1) / 2, y_cb, w_cb1, fs["cb_h"]),
            frac(x3 + (S - w_cb2) / 2, y_cb, w_cb2, fs["cb_h"]))


def _blocks(ax, blocks, fs, rows):
    n = blocks[-1]["end"]
    for k, b in enumerate(blocks[:-1]):
        lw = fs["sep_ab"] if k == 2 else fs["sep"]
        ax.axhline(b["end"] - 0.5, color="white", lw=lw)
        ax.axvline(b["end"] - 0.5, color="white", lw=lw)
    ticks = [b["centre"] for b in blocks]
    ax.set_xticks(ticks, [b["name"] for b in blocks], fontsize=fs["tick"])
    ax.set_yticks(ticks, [b["name"] for b in blocks] if rows else [], fontsize=fs["tick"])
    ax.tick_params(length=0, pad=2)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _colourbar(fig, cax, im, label, fs, ticks=None):
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.solids.set_rasterized(False)          # keep the colour ramp vector
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=fs["tick"], length=2, width=0.5, pad=1.5)
    cb.set_label(label, fontsize=fs["cbar"], labelpad=2)
    return cb


def figure(data, P_mix, P_eff, log_ratio, both, order, blocks, fs):
    fig = plt.figure(figsize=fs["size"])
    r1, r2, r3, c1, c2 = _layout(fs)
    ix = np.ix_(order, order)
    lo = np.log10(FLOOR)
    with np.errstate(divide="ignore"):
        L_mix = np.log10(np.maximum(P_mix[ix], FLOOR))
        L_eff = np.log10(np.maximum(P_eff[ix], FLOOR))
    hi = max(L_mix.max(), L_eff.max())
    for M in (L_mix, L_eff):
        np.fill_diagonal(M, lo)                # the diagonal is 0 by definition: floor colour
    lim = data["ratio_colour_limit_log10"]
    R = np.clip(log_ratio[ix], -lim, lim)       # +-inf (one side below 1e-300) saturate
    # pairs where both weights are below the colour floor of panels 1-2 (white there) carry no weight
    # in either matrix: neutral grey, not a saturated ratio of two negligible numbers
    R[(P_mix[ix] < FLOOR) & (P_eff[ix] < FLOOR)] = np.nan
    np.fill_diagonal(R, np.nan)

    panels = [(r1, L_mix, "multiscale", True), (r2, L_eff, f"single perplexity K = {data['K_eff']}", False),
              (r3, R, "ratio", False)]
    ims = []
    for rect, M, title, rows in panels:
        ax = fig.add_axes(rect)
        if M is R:
            im = ax.imshow(M, cmap=RATIO_CMAP, vmin=-lim, vmax=lim, interpolation="none")
        else:
            im = ax.imshow(M, cmap="Blues", vmin=lo, vmax=hi, interpolation="none")
        _blocks(ax, blocks, fs, rows)
        ax.set_title(title, loc="left", fontsize=fs["title"], pad=3)
        ims.append(im)
    _colourbar(fig, fig.add_axes(c1), ims[0], r"$\log_{10} p_{ij}$", fs)
    cb = _colourbar(fig, fig.add_axes(c2), ims[2], r"$\log_{10}(P_{\mathrm{mix}}/P_{K_{\mathrm{eff}}})$", fs,
                    ticks=[-2, 0, 2])
    # end labels at the two ends of the bar: mixture lighter (left, blue) / heavier (right, orange)
    cb.ax.text(-0.04, 0.5, "lighter", transform=cb.ax.transAxes, ha="right", va="center", fontsize=fs["tick"],
               color=TEXT)
    cb.ax.text(1.04, 0.5, "heavier", transform=cb.ax.transAxes, ha="left", va="center", fontsize=fs["tick"],
               color=TEXT)
    return fig


def _check_fits(fig, name, min_pt=7.5):
    """Nothing outside the page, no text below min_pt."""
    from matplotlib.text import Text
    r = fig.canvas.get_renderer()
    bb, (w, h) = fig.get_tightbbox(r), fig.get_size_inches()
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > w + 0.005 or bb.y1 > h + 0.005:
        raise RuntimeError(f"{name}: drawn outside the {w} x {h} in page: {bb}")
    small = [t.get_text() for t in fig.findobj(Text) if t.get_text().strip() and t.get_fontsize() < min_pt]
    if small:
        raise RuntimeError(f"{name}: text below {min_pt} pt: {small}")


def main():
    data, P_mix, P_eff, log_ratio, both, order, blocks = compute()
    fig = figure(data, P_mix, P_eff, log_ratio, both, order, blocks, SLIDE)
    _check_fits(fig, "fig04_effective_perplexity_slide")
    with plt.rc_context({"savefig.bbox": "standard"}):            # exact page size
        save(fig, OUT / "fig04_effective_perplexity_slide")
    plt.close(fig)

    p = data["Perp_i"]
    print(f"Perp_i: median {p['median']:.2f}, min {p['min']:.2f}, max {p['max']:.2f}, mean {p['mean']:.2f}; "
          f"tiny points median {p['median_tiny_points']:.2f}, subcluster points {p['median_subcluster_points']:.2f}")
    print(f"K_s^a K_l^(1-a) = {data['K_s^alpha_K_l^(1-alpha)']:.2f}; mean Perp_i / that = "
          f"{data['mean_Perp_i_over_geometric']:.3f}; mean e^JS_i = {data['mean_exp_JS_i']:.3f} "
          f"(range {data['exp_JS_i_min_max']}); identity err {data['identity_check_max_abs(Perp_i/geo - e^JS_i)']:.1e}")
    print(f"K_eff = {data['K_eff']}; P_mix identity err {data['P_mix_equals_alpha_Ps_plus_(1-alpha)_Pl_max_abs_diff']:.1e}; "
          f"ratio colour limit +-{data['ratio_colour_limit_log10']:.2f}")
    print(f"{'block':>32} | mass mix  mass eff  ratio | mean log10 | median log10 | n (both>1e-12)/n")
    for k, b in data["ratio_by_block"].items():
        ml = "  -" if b["mean_log10_ratio"] is None else f"{b['mean_log10_ratio']:+.2f}"
        md = "  -" if b["median_log10_ratio"] is None else f"{b['median_log10_ratio']:+.2f}"
        print(f"{k:>32} | {b['mass_mix']:.4f}  {b['mass_eff']:.4f}  {b['mass_ratio_mix_over_eff']:6.2f} | "
              f"{ml:>9} | {md:>9} | {b['n_pairs_with_both_gt_1e-12']}/{b['n_pairs']}")


if __name__ == "__main__":
    main()

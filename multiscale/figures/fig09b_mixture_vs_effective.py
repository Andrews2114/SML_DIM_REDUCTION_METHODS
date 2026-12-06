"""Fig. 09b — the multiscale row next to the single perplexity of the same size, and their difference.

Same data, point and exact rows as fig09 (``make_two_groups_tiny_2d``, the tiny-group-0 point nearest its
group's centre): p_eff = p_{j|i} at K = K_eff (exp(H) of the multiscale row, rounded) and
p_mix = 0.5 p(K = 10) + 0.5 p(K = 300). Both rows sum to 1, so their difference sums to 0; the third panel
shows d_j = (p_mix - p_eff) / max_j |p_mix - p_eff| in [-1, 1] on a symmetric log scale (linear below
LINTHRESH), orange = multiscale gives j more, blue = the single perplexity gives j more.
Maps zoomed to group A (bounding box + 8 %); group B not drawn. No t-SNE runs.

Run from the repository root:
    python -m multiscale.figures.fig09b_mixture_vs_effective
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, SymLogNorm

from multiscale.data.two_groups_tiny import make_two_groups_tiny_2d
from multiscale.figures import fig09_neighbour_heatmaps as f9
from multiscale.figures.fig01_perplexity_dilemma import OUT, _save_json
from multiscale.figures.fig06_tuning_robustness import check
from multiscale.figures.style import MUTED, TEXT, plt, save

METRICS_FILE = OUT / "fig09b_metrics.json"
LINTHRESH = 1e-4                          # |d| below this: linear part of the symlog scale
# as fig04's ratio panel: blue = mixture lighter, neutral at 0, orange = mixture heavier
DIFF_CMAP = LinearSegmentedColormap.from_list("lighter_heavier", ["#1f4e9c", "#7fa3d6", "#e6e6e6",
                                                                  "#eba16b", "#a8471c"])

SLIDE = dict(size=(5.6, 2.6), left=0.02, right=0.02, gap=0.10, title=9, subtitle=8, tick=8, label=8,
             s_pt=12, s_tiny=22, ring_lw=1.2, top=0.03, title_h=0.30, map_h=1.62, cb_gap=0.10, cb_h=0.07,
             cb_frac12=0.62, cb_frac3=0.94)
REPORT = dict(SLIDE, size=(6.3, 2.6))


def compute():
    X, parent, sub, tiny = make_two_groups_tiny_2d()
    i = f9.selected_point(X, tiny)
    cat, host = f9.categories(X, parent, sub, tiny, i)
    ks, kl, a = f9.MIX
    p_mix = a * f9.full_row(X, i, ks) + (1 - a) * f9.full_row(X, i, kl)
    K_eff = int(round(f9.perplexity(p_mix)))
    p_eff = f9.full_row(X, i, K_eff)
    diff = p_mix - p_eff
    scale = np.abs(diff).max()
    d = diff / scale
    sh_mix, sh_eff = f9.shares(p_mix, cat), f9.shares(p_eff, cat)
    data = {"selected_point": int(i), "K_eff": K_eff,
            "perplexity_exp_H": {"multiscale": f9.perplexity(p_mix), "one_perplexity": f9.perplexity(p_eff)},
            "difference": "d_j = (p_mix - p_eff) / max_j |p_mix - p_eff|",
            "max_abs_difference": float(scale), "argmax_abs_difference_category": f9.CATS[cat[np.abs(diff).argmax()]],
            "mass_moved_total_variation": float(0.5 * np.abs(diff).sum()),
            "share_change_multiscale_minus_one_perplexity": {c: sh_mix[c] - sh_eff[c] for c in f9.CATS},
            "mass_shares": {"multiscale": sh_mix, "one_perplexity": sh_eff},
            "n_group_A_points": {"multiscale_higher": int(np.sum((diff > 0) & (parent == 0))),
                                 "one_perplexity_higher": int(np.sum((diff < 0) & (parent == 0)))}}
    _save_json(data, METRICS_FILE)
    return data, X, parent, tiny, i, p_mix, p_eff, d


def _map(fig, ax, X, tiny, idx, values, norm, cmap, L, low_grey=None):
    """Points idx coloured by values (tiny groups larger, thin dark edge); largest |value| on top.
    low_grey: values below it drawn first in light grey."""
    if low_grey is not None:
        low = idx[values[idx] < low_grey]
        ax.scatter(X[low, 0], X[low, 1], s=np.where(tiny[low] >= 0, L["s_tiny"], L["s_pt"]), c=f9.GREY,
                   edgecolors=[f9.TINY_EDGE if t >= 0 else "none" for t in tiny[low]], linewidths=0.3, zorder=1)
        idx = idx[values[idx] >= low_grey]
    idx = idx[np.argsort(np.abs(values[idx]))]
    is_t = tiny[idx] >= 0
    sc = ax.scatter(X[idx[~is_t], 0], X[idx[~is_t], 1], s=L["s_pt"], c=values[idx[~is_t]], cmap=cmap, norm=norm,
                    linewidths=0, zorder=2)
    ax.scatter(X[idx[is_t], 0], X[idx[is_t], 1], s=L["s_tiny"], c=values[idx[is_t]], cmap=cmap, norm=norm,
               edgecolors=f9.TINY_EDGE, linewidths=0.3, zorder=3)
    return sc


def figure(data, X, parent, tiny, i, p_mix, p_eff, d, L):
    W, H = L["size"]
    fig = plt.figure(figsize=(W, H))
    box_w = (W - L["left"] - L["right"] - 2 * L["gap"]) / 3
    xlim, ylim = f9._limits(X[parent == 0], box_w, L["map_h"])
    shown = np.flatnonzero((parent == 0) & (np.arange(len(X)) != i))
    ks, kl, a = f9.MIX
    K_eff = data["K_eff"]
    pnorm = LogNorm(f9.FLOOR, max(p_mix.max(), p_eff.max()))
    dnorm = SymLogNorm(linthresh=LINTHRESH, linscale=0.5, vmin=-1, vmax=1, base=10)
    panels = [(p_eff, f"one perplexity, K = {K_eff}", "effective perplexity", "p"),
              (p_mix, "multiscale", rf"K = {ks} & {kl}, $\alpha$ = 1/2", "p"),
              (d, "difference", "multiscale minus one perplexity", "d")]
    y_title = H - L["top"]
    y_map = y_title - L["title_h"] - L["map_h"]
    y_cb = y_map - L["cb_gap"] - L["cb_h"]
    scs, x0s = [], []
    for k, (vals, title, subtitle, kind) in enumerate(panels):
        x0 = L["left"] + k * (box_w + L["gap"])
        x0s.append(x0)
        ax = fig.add_axes([x0 / W, y_map / H, box_w / W, L["map_h"] / H])
        if kind == "p":
            sc = _map(fig, ax, X, tiny, shown, vals, pnorm, plt.get_cmap("plasma"), L, low_grey=f9.FLOOR)
        else:
            sc = _map(fig, ax, X, tiny, shown, vals, dnorm, DIFF_CMAP, L)
        ax.scatter([X[i, 0]], [X[i, 1]], s=L["s_tiny"], c="white", edgecolors=f9.TINY_EDGE, linewidths=0.3,
                   zorder=4)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(f9.FRAME)
            sp.set_linewidth(0.5)
        fig.text(x0 / W, y_title / H, title, fontsize=L["title"], ha="left", va="top")
        fig.text(x0 / W, (y_title - L["title"] * 1.3 / 72) / H, subtitle, fontsize=L["subtitle"], color=MUTED,
                 ha="left", va="top")
        fig.canvas.draw()
        f9._ring_and_label(fig, ax, X, i, tiny, shown, L)
        scs.append(sc)

    def bar(sc, x_centre, width, ticks, labels):
        cax = fig.add_axes([(x_centre - width / 2) / W, y_cb / H, width / W, L["cb_h"] / H])
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks, labels=labels)
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=L["tick"], length=2.5, pad=1.5, width=0.5)
        cb.outline.set_linewidth(0.5)
        cb.solids.set_rasterized(False)
        return cb

    # probability bar centred under panels 1-2
    vmax = pnorm.vmax
    pt = [10.0 ** e for e in (-6, -4, -2, 0) if 10.0 ** e <= vmax * (1 + 1e-9)]
    span12 = 2 * box_w + L["gap"]
    cb1 = bar(scs[0], x0s[0] + span12 / 2, L["cb_frac12"] * span12, pt,
              [f"$10^{{{int(np.log10(v))}}}$" for v in pt])
    cb1.set_label("probability that the marked point picks j (log scale)", fontsize=L["label"], labelpad=2)
    # difference bar under panel 3; end labels say which row gives j more
    dt = [-1, -1e-2, 0, 1e-2, 1]
    cb2 = bar(scs[2], x0s[2] + box_w / 2, L["cb_frac3"] * box_w, dt,
              [r"$-1$", r"$-10^{-2}$", "0", r"$10^{-2}$", "1"])
    cb2.ax.text(0, -2.6, f"K = {K_eff} more", transform=cb2.ax.transAxes, ha="left", va="top",
                fontsize=L["label"], color=DIFF_CMAP(0.0))
    cb2.ax.text(1, -2.6, "multiscale more", transform=cb2.ax.transAxes, ha="right", va="top",
                fontsize=L["label"], color=DIFF_CMAP(1.0))
    return fig


def main():
    data, X, parent, tiny, i, p_mix, p_eff, d = compute()
    for L, name in [(SLIDE, "fig09b_mixture_vs_effective_slide"), (REPORT, "fig09b_mixture_vs_effective_report")]:
        fig = figure(data, X, parent, tiny, i, p_mix, p_eff, d, L)
        check(fig, name, min_pt=7.5)
        with plt.rc_context({"savefig.bbox": "standard"}):
            save(fig, OUT / name)
        plt.close(fig)
        print(f"{name}: {L['size'][0]} x {L['size'][1]} in")
    print(f"K_eff = {data['K_eff']}; max |p_mix - p_eff| = {data['max_abs_difference']:.4f} "
          f"({data['argmax_abs_difference_category']}); mass moved (TV) = {data['mass_moved_total_variation']:.3f}")
    print("share change (multiscale - one perplexity): " +
          ", ".join(f"{c} {100 * v:+.1f} pp" for c, v in data["share_change_multiscale_minus_one_perplexity"].items()))
    print("group A points:", data["n_group_A_points"])


if __name__ == "__main__":
    main()

"""Fig. 09 — where one point's neighbour probability goes: single perplexities vs multiscale.

Data: ``make_two_groups_tiny_2d`` (the three-scale structure with the points truly in the plane), so the
picture is the data itself, not a t-SNE map. Selected point i = the tiny-group-0 point closest to its
group's centre. Exact dense conditional rows p_{j|i} (Gaussian, sigma_i by binary search so that exp(H) = K).

Main figure: K = 10 | K = 300 | one perplexity K = K_eff | multiscale 0.5 p(K = 10) + 0.5 p(K = 300),
K_eff = exp(H) of the multiscale row, rounded (the single perplexity of the same size).
Intro variant: K = 5 | K = 30 | K = 300.
Maps are zoomed to group A (bounding box + 8 %); group B is not drawn, its share is in the bars.
Under each map: a 100 % bar of the mass on own tiny group / host subcluster / rest of group A / group B
(host = subcluster with the nearest centre to the tiny group's centre).
fig09_metrics.json also holds a small exploration (alpha, K_l, distance between the groups) of how much
the multiscale row differs from the single row of the same perplexity. No t-SNE runs.

Run from the repository root:
    python -m multiscale.figures.fig09_neighbour_heatmaps
"""

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Patch

from multiscale.affinity import conditional_row
from multiscale.data.two_groups_tiny import make_two_groups_tiny_2d
from multiscale.figures.fig01_perplexity_dilemma import OUT, _save_json
from multiscale.figures.fig06_tuning_robustness import check
from multiscale.figures.style import MUTED, TEXT, plt, save

METRICS_FILE = OUT / "fig09_metrics.json"
MIX = (10, 300, 0.5)                      # K_s, K_l, alpha (weight on K_s)
FLOOR = 1e-6
GREY = "#d9d6cb"
FRAME = "#c8c8c8"
TINY_EDGE = "#1a1a1a"
CATS = ["own tiny group", "host subcluster", "rest of group A", "group B"]
CAT_COLOURS = ["#1B2238", "#3a7bd5", "#8cb6ef", "#e0782f"]
CAT_TEXT = ["white", "white", TEXT, TEXT]
MIN_LABEL_SHARE = 0.08
CBAR_LABEL = "probability that the marked point picks j as its neighbour (log scale)"
EXPLORE = dict(group_dist=[24.0, 18.0, 15.0], K_l=[300, 150, 100], alpha=[0.3, 0.5, 0.7])


# --------------------------------------------------------------------------- #
# computation
# --------------------------------------------------------------------------- #
def selected_point(X, tiny):
    idx = np.flatnonzero(tiny == 0)
    c = X[idx].mean(0)
    return int(idx[np.argmin(np.linalg.norm(X[idx] - c, axis=1))])


def full_row(X, i, K):
    """p_{j|i} over all j (p_{i|i} = 0)."""
    others = np.delete(np.arange(len(X)), i)
    p = np.zeros(len(X))
    p[others] = conditional_row(((X[others] - X[i]) ** 2).sum(1), K)
    return p


def perplexity(p):
    q = p[p > 0]
    return float(np.exp(-np.sum(q * np.log(q))))


def categories(X, parent, sub, tiny, i):
    """Category of every point j, as seen from i (a tiny-group-0 point of group A): 0..3 as CATS."""
    t = tiny[i]
    C = np.array([X[sub == s].mean(0) for s in range(sub.max() + 1)])
    host = int(np.argmin(np.linalg.norm(C - X[tiny == t].mean(0), axis=1)))
    cat = np.where(parent != parent[i], 3, 2)
    cat[sub == host] = 1
    cat[tiny == t] = 0
    return cat, host


def shares(p, cat):
    return {c: float(p[cat == k].sum()) for k, c in enumerate(CATS)}


def explore():
    """Multiscale row vs the single row at its own perplexity, for a few alpha, K_l, group distances."""
    out = []
    ks = MIX[0]
    for dist in EXPLORE["group_dist"]:
        X, parent, sub, tiny = make_two_groups_tiny_2d(group_dist=dist)
        i = selected_point(X, tiny)
        cat, _ = categories(X, parent, sub, tiny, i)
        rs = full_row(X, i, ks)
        for kl in EXPLORE["K_l"]:
            rl = full_row(X, i, kl)
            for a in EXPLORE["alpha"]:
                pm = a * rs + (1 - a) * rl
                ke = int(round(perplexity(pm)))
                pe = full_row(X, i, ke)
                out.append({"group_dist": dist, "K_s": ks, "K_l": kl, "alpha": a, "K_eff": ke,
                            "multiscale": shares(pm, cat), "single_K_eff": shares(pe, cat),
                            "total_variation": float(0.5 * np.abs(pm - pe).sum())})
    return out


def key_name(key, K_eff):
    if key == "multiscale":
        return "multiscale"
    return f"K = {K_eff if key == 'K_eff' else key}"


def compute():
    X, parent, sub, tiny = make_two_groups_tiny_2d()
    i = selected_point(X, tiny)
    cat, host = categories(X, parent, sub, tiny, i)
    ks, kl, a = MIX
    rows = {K: full_row(X, i, K) for K in (5, 10, 30, 300)}
    mix = a * rows[ks] + (1 - a) * rows[kl]
    K_eff = int(round(perplexity(mix)))
    rows["K_eff"] = full_row(X, i, K_eff)
    rows["multiscale"] = mix
    panels = {}
    for key, p in rows.items():
        panels[key_name(key, K_eff)] = {
            "perplexity_exp_H": perplexity(p), "mass_shares": shares(p, cat), "max_p": float(p.max()),
            "n_group_A_points_below_1e-6": int(np.sum((p < FLOOR) & (parent == 0)) - 1)}
    data = {"data": "make_two_groups_tiny_2d() defaults (932 points in the plane)",
            "selected_point": {"index": i, "xy": X[i].round(4).tolist(), "tiny_group": int(tiny[i]),
                               "host_subcluster": host},
            "rows": "exact dense p_{j|i}, sigma_i by binary search to exp(H) = K (natural log); "
                    f"multiscale = {a} p(K = {ks}) + {1 - a} p(K = {kl})",
            "K_eff": K_eff, "K_eff_definition": "exp(H) of the multiscale row, rounded",
            "categories": "own tiny group (i excluded), host subcluster (nearest centre to the tiny group's "
                          "centre), rest of group A (other subclusters + the other tiny group), group B",
            "panels": panels,
            "exploration": {"question": "which alpha / K_l / group distance makes the multiscale row differ most "
                                        "from the single row of the same perplexity (K_eff)?",
                            "total_variation": "0.5 * sum_j |p_mix - p_K_eff|", "runs": explore()}}
    _save_json(data, METRICS_FILE)
    return data, X, parent, tiny, i, rows, K_eff


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
# lengths in inches, fonts in pt; vertical stack from the top
SLIDE = dict(size=(5.6, 2.6), left=0.02, right=0.02, gap=0.08, title=9, subtitle=8, tick=8, label=8, bar_text=7.5,
             legend=8, s_pt=12, s_tiny=22, ring_lw=1.2, top=0.03, title_h=0.30, map_h=1.28, bar_gap=0.05,
             bar_h=0.15, legend_gap=0.03, legend_h=0.17, cb_gap=0.06, cb_w=0.55, cb_h=0.07)
REPORT = dict(SLIDE, size=(6.3, 2.6))


def _limits(XA, box_w, box_h, margin=0.08):
    """Group A's bounding box + margin, widened to fill a box_w x box_h box at equal aspect."""
    lo, hi = XA.min(0), XA.max(0)
    c, span = (lo + hi) / 2, (hi - lo) * (1 + 2 * margin)
    if span[0] / span[1] < box_w / box_h:
        span[0] = span[1] * box_w / box_h
    else:
        span[1] = span[0] * box_h / box_w
    return (c[0] - span[0] / 2, c[0] + span[0] / 2), (c[1] - span[1] / 2, c[1] + span[1] / 2)


def _ring_and_label(fig, ax, X, i, tiny, others, L):
    """Black hollow ring around point i enclosing its tiny group (clear of the group's markers), and
    "this point" outside the data with a thin leader line, at the nearest spot that covers no point."""
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72                                           # display pixels per point
    to_disp, inv = ax.transData.transform, ax.transData.inverted()
    P = to_disp(X[others])
    c = to_disp(X[i : i + 1])[0]
    own = to_disp(X[tiny == tiny[i]])
    rad = np.linalg.norm(own - c, axis=1).max() + (np.sqrt(L["s_tiny"]) / 2 + L["ring_lw"] / 2 + 1.0) * pt
    rad_data = np.linalg.norm(inv.transform(c + [rad, 0]) - X[i])
    ax.add_patch(Circle(X[i], rad_data, fill=False, ec="black", lw=L["ring_lw"], zorder=7))
    # the ring must stay off every tiny-group marker: check the closest one
    gap = rad - np.linalg.norm(own - c, axis=1).max() - (np.sqrt(L["s_tiny"]) / 2 + L["ring_lw"] / 2) * pt
    assert gap > 0
    ax_box = ax.get_window_extent(r)
    clear = (np.sqrt(L["s_pt"]) / 2 + 0.8) * pt                 # leader / text keep this far from point centres
    for label in ("this point", "this\npoint"):                 # two lines only if one line fits nowhere
      for dist in np.arange(6, 70, 2) * pt:
          for ang in np.deg2rad(np.arange(90, 450, 15) % 360):
              u = np.array([np.cos(ang), np.sin(ang)])
              a0, a1 = c + u * (rad + 1.5 * pt), c + u * (rad + dist)
              seg = a1 - a0
              s = np.clip(((P - a0) @ seg) / (seg @ seg), 0, 1)
              if np.linalg.norm(P - (a0 + s[:, None] * seg), axis=1).min() < clear:
                  continue
              for ha in ("left", "center", "right"):
                  for va in ("bottom", "center", "top"):
                      t = ax.text(*inv.transform(a1), label, fontsize=L["label"], ha=ha, va=va, zorder=8,
                                multialignment="left", linespacing=1.0)
                      b = t.get_window_extent(r).padded(1.0 * pt)
                      inside = ax_box.x0 < b.x0 and b.x1 < ax_box.x1 and ax_box.y0 < b.y0 and b.y1 < ax_box.y1
                      covers = np.any((P[:, 0] > b.x0 - clear) & (P[:, 0] < b.x1 + clear) &
                                      (P[:, 1] > b.y0 - clear) & (P[:, 1] < b.y1 + clear))
                      q = np.clip(c, [b.x0, b.y0], [b.x1, b.y1])          # box point nearest the ring centre
                      off_ring = np.linalg.norm(q - c) > rad + 2 * pt
                      if inside and not covers and off_ring:
                          ax.plot(*inv.transform(np.vstack([a0, a1])).T, color="black", lw=0.5, zorder=7)
                          return
                      t.remove()
    raise RuntimeError("no free spot for the 'this point' label")


def _bar(ax, sh, L):
    left = 0.0
    for c, col, tcol in zip(CATS, CAT_COLOURS, CAT_TEXT):
        v = sh[c]
        ax.barh(0.5, v, left=left, height=1.0, color=col, edgecolor="white", linewidth=0.4)
        if v >= MIN_LABEL_SHARE:
            t = ax.text(left + v / 2, 0.5, f"{round(100 * v)}%", ha="center", va="center", fontsize=L["bar_text"],
                        color=tcol)
            fig = ax.figure
            seg_px = ax.transData.transform([[left + v, 0]])[0, 0] - ax.transData.transform([[left, 0]])[0, 0]
            if t.get_window_extent(fig.canvas.get_renderer()).width > seg_px - 2 * fig.dpi / 72:
                t.remove()                      # does not fit inside its segment
        left += v
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def figure(data, X, parent, tiny, i, rows, panels, L):
    """panels: [(row key, title, subtitle or None)]."""
    W, H = L["size"]
    if not any(sub_ for *_, sub_ in panels):            # no subtitles: their line goes to the maps
        spare = L["subtitle"] * 1.3 / 72
        L = dict(L, title_h=L["title_h"] - spare, map_h=L["map_h"] + spare)
    fig = plt.figure(figsize=(W, H))
    n = len(panels)
    box_w = (W - L["left"] - L["right"] - (n - 1) * L["gap"]) / n
    xlim, ylim = _limits(X[parent == 0], box_w, L["map_h"])
    shown = np.flatnonzero((parent == 0) & (np.arange(len(X)) != i))      # group A without i
    vmax = max(rows[k].max() for k, *_ in panels)
    norm, cmap = LogNorm(FLOOR, vmax), plt.get_cmap("plasma")
    y_title = H - L["top"]
    y_map = y_title - L["title_h"] - L["map_h"]
    y_bar = y_map - L["bar_gap"] - L["bar_h"]
    y_leg = y_bar - L["legend_gap"]                     # legend top
    y_cb = y_leg - L["legend_h"] - L["cb_gap"] - L["cb_h"]
    for k, (key, title, subtitle) in enumerate(panels):
        x0 = L["left"] + k * (box_w + L["gap"])
        ax = fig.add_axes([x0 / W, y_map / H, box_w / W, L["map_h"] / H])
        p = rows[key]
        low = shown[p[shown] < FLOOR]
        ax.scatter(X[low, 0], X[low, 1], s=np.where(tiny[low] >= 0, L["s_tiny"], L["s_pt"]), c=GREY,
                   edgecolors=[TINY_EDGE if t >= 0 else "none" for t in tiny[low]], linewidths=0.3, zorder=1)
        hi = shown[p[shown] >= FLOOR]
        hi = hi[np.argsort(p[hi])]                       # higher mass on top
        is_t = tiny[hi] >= 0
        sc = ax.scatter(X[hi[~is_t], 0], X[hi[~is_t], 1], s=L["s_pt"], c=p[hi[~is_t]], cmap=cmap, norm=norm,
                        linewidths=0, zorder=2)
        ax.scatter(X[hi[is_t], 0], X[hi[is_t], 1], s=L["s_tiny"], c=p[hi[is_t]], cmap=cmap, norm=norm,
                   edgecolors=TINY_EDGE, linewidths=0.3, zorder=3)
        ax.scatter([X[i, 0]], [X[i, 1]], s=L["s_tiny"], c="white", edgecolors=TINY_EDGE, linewidths=0.3, zorder=4)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(FRAME)
            sp.set_linewidth(0.5)
        fig.text(x0 / W, y_title / H, title, fontsize=L["title"], ha="left", va="top")
        if subtitle:
            fig.text(x0 / W, (y_title - L["title"] * 1.3 / 72) / H, subtitle, fontsize=L["subtitle"], color=MUTED,
                     ha="left", va="top")
        fig.canvas.draw()
        _ring_and_label(fig, ax, X, i, tiny, shown, L)
        bax = fig.add_axes([x0 / W, y_bar / H, box_w / W, L["bar_h"] / H])
        _bar(bax, data["panels"][key_name(key, data["K_eff"])]["mass_shares"], L)
    # segment legend (once) and colour bar, centred under the row
    mid = (L["left"] + (W - L["right"])) / 2 / W
    fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=lab) for c, lab in zip(CAT_COLOURS, CATS)],
               loc="upper center", bbox_to_anchor=(mid, y_leg / H), ncol=4, fontsize=L["legend"], frameon=False,
               handlelength=1.0, handleheight=0.8, handletextpad=0.35, columnspacing=1.2, borderaxespad=0.0,
               borderpad=0.1)
    cb_w = L["cb_w"] * (W - L["left"] - L["right"])
    cax = fig.add_axes([(W - cb_w) / 2 / W, y_cb / H, cb_w / W, L["cb_h"] / H])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    ticks = [10.0 ** e for e in (-6, -4, -2, 0) if 10.0 ** e <= vmax * (1 + 1e-9)]
    cb.set_ticks(ticks, labels=[f"$10^{{{int(np.log10(v))}}}$" for v in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=L["tick"], length=2.5, pad=1.5, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.solids.set_rasterized(False)
    cb.set_label(CBAR_LABEL, fontsize=L["label"], labelpad=2)
    return fig


def make_figures(data, X, parent, tiny, i, rows, K_eff):
    ks, kl, a = MIX
    main = [(ks, f"K = {ks}", "small scale"), (kl, f"K = {kl}", "large scale"),
            ("K_eff", f"one perplexity, K = {K_eff}", "same size as multiscale"),
            ("multiscale", "multiscale", rf"K = {ks} & {kl}, $\alpha$ = 1/2")]
    intro = [(5, "K = 5", None), (30, "K = 30", None), (300, "K = 300", None)]
    for panels, L, name in [(main, SLIDE, "fig09_neighbour_heatmaps_slide"),
                            (intro, SLIDE, "fig09_neighbour_heatmaps_intro_slide"),
                            (main, REPORT, "fig09_neighbour_heatmaps_report")]:
        fig = figure(data, X, parent, tiny, i, rows, panels, L)
        check(fig, name, min_pt=7.5)
        with plt.rc_context({"savefig.bbox": "standard"}):
            save(fig, OUT / name)
        plt.close(fig)
        print(f"{name}: {L['size'][0]} x {L['size'][1]} in")


def main():
    data, X, parent, tiny, i, rows, K_eff = compute()
    make_figures(data, X, parent, tiny, i, rows, K_eff)
    s = data["selected_point"]
    print(f"selected point {s['index']} at {s['xy']} (tiny group {s['tiny_group']}, host subcluster "
          f"{s['host_subcluster']}); K_eff = {K_eff}")
    print(f"{'':>11} | {'exp(H)':>7} | " + " | ".join(f"{c:>15}" for c in CATS) + " | max p | A pts < 1e-6")
    for nm, pnl in data["panels"].items():
        print(f"{nm:>11} | {pnl['perplexity_exp_H']:7.2f} | "
              + " | ".join(f"{100 * pnl['mass_shares'][c]:14.2f}%" for c in CATS)
              + f" | {pnl['max_p']:.3g} | {pnl['n_group_A_points_below_1e-6']}")


if __name__ == "__main__":
    main()

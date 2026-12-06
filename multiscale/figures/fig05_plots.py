"""Figures for fig05 (regularization path, choosing mu, alternative regularizers).

Called from fig05_regularization_path.main and fig05_alternatives.main; can also redraw
everything from the caches and out/fig05_metrics.json:
    python -m multiscale.figures.fig05_plots
"""

import json

import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from multiscale.figures.fig01_perplexity_dilemma import draw_map, legend_handles
from multiscale.figures.fig03_loss_tradeoff import _place_labels
from multiscale.figures.fig05_regularization_path import METRICS_FILE, OUT, SEEDS, alpha_label, path_interpolants
from multiscale.figures.style import MUTED, TEXT, meaningful_grid, plt, save

THUMB_ALPHAS = [1.0, 0.75, 0.5, 0.25, 0.0]           # mu = 0, 1/3, 1, 3, inf
LABELLED_ALPHAS = set(THUMB_ALPHAS)
RULE_MARKER = {"balanced": ("s", "balanced rule"), "chord": ("^", "chord rule"),
               "L-curve corner": ("D", "L-curve corner")}
ALT_MARKER = {"exag2": ("p", r"exaggeration $\gamma$ = 2"), "exag4": ("p", r"exaggeration $\gamma$ = 4"),
              "exag12": ("p", r"exaggeration $\gamma$ = 12"), "pca": ("h", "PCA init"),
              "warm300": ("*", "warm start from K = 300"),
              "warm300_noee": ("X", "warm start, no early exag."),
              "warm300raw_noee": ("P", "warm start (own scale), no early exag.")}
XLABEL = r"$C_s$: mismatch with small-scale neighbours"
YLABEL = r"$C_\ell$: mismatch with large-scale neighbours"

SLIDE = dict(title=15, axis=12.5, tick=10.5, label=12, legend=10.5, pt=50, rule=(190, 230, 120), lw=1.0,
             offset=7, thumb_title=13, thumb_text=10.5, thumb_s=2.2, thumb_tiny=12, thumb_lw=0.4)
REPORT = dict(title=9, axis=8, tick=8, label=8, legend=8, pt=16, rule=(60, 75, 40), lw=0.6, offset=3.5,
              thumb_title=8, thumb_text=8, thumb_s=0.5, thumb_tiny=3.5, thumb_lw=0.3, wrap_ylabel=True,
              xpad_right=0.27)


# real size on a 16:9 Beamer slide (fig05a 5.4 x 2.5 in): no figure title, 8 / 9 pt text
BEAMER = dict(title=None, axis=9, tick=8, label=8, legend=8, pt=9, rule=(36, 44, 24), lw=0.5, offset=2.5,
              thumb_title=9, thumb_text=8, thumb_s=0.25, thumb_tiny=2.2, thumb_lw=0.25, wrap_ylabel=True,
              xpad_right=0.30, thumb_wrap=True, thumb_ms=3, thumb_legend=8, thumb_legend_mew=0.5, title_pad=3,
              short_legend=True)


def mu_tex(label):
    """'$\\mu$ = 1/3' etc.; Latin Modern has no Greek glyphs, so Greek letters go through mathtext."""
    return r"$\mu$ = " + (r"$\infty$" if label == "∞" else label)


def _mu_text(p):
    return mu_tex(p["mu_label"])


# --------------------------------------------------------------------------- #
# path panel
# --------------------------------------------------------------------------- #
def draw_path(fig, ax, data, fs, alternatives=None, legend=True, minimal=False):
    """minimal: only the curve and the three rule markers (no grid points, no win key); mu labelled at the
    two ends only."""
    path, rules = data["path"], data["rules"]
    x = np.array([p["C_s_mean"] for p in path])
    y = np.array([p["C_l_mean"] for p in path])
    win = np.array([p["wins"] for p in path])
    meaningful_grid(ax)
    f_s, f_l, *_ = path_interpolants(path)            # the continuous path (monotone cubics in alpha)
    aa = np.linspace(0, 1, 801)
    curve = np.column_stack([f_s(aa), f_l(aa)])
    ax.plot(curve[:, 0], curve[:, 1], color="#6b6b6b", lw=fs["lw"], zorder=2)
    if not minimal:
        ax.scatter(x[win], y[win], s=fs["pt"], color="black", lw=0, zorder=4)
        ax.scatter(x[~win], y[~win], s=fs["pt"], facecolor="white", edgecolor="black", lw=fs["lw"], zorder=4)
    alphas = [p["alpha"] for p in path]
    cont = {r["rule"]: r for r in data.get("continuous", {}).get("rules", [])}
    rule_at, rule_labels = [], []                  # (position, marker area) for label avoidance; legend text
    for (name, (marker, lab)), size in zip(RULE_MARKER.items(), fs["rule"]):
        if fs.get("short_legend"):                 # Beamer: "balanced", "chord" (+ alpha*)
            lab = lab.replace(" rule", "")
        r = next(r for r in rules if r["rule"] == name)
        i = alphas.index(r["alpha"])
        c = cont.get(name)
        if c and round(c["alpha_star"], 3) != r["alpha"]:
            # the continuous optimum differs from the grid choice: mark it on the interpolated path
            xy = (c["C_s"], c["C_l"])
            lab = rf"{lab} ($\alpha^{{*}}\!$ = {c['alpha_star']:.3f})"
        else:
            xy = (x[i], y[i])
        rule_at.append((xy, size))
        rule_labels.append(lab)
        ax.scatter([xy[0]], [xy[1]], s=size, marker=marker, facecolor="none", edgecolor="#333333",
                   lw=fs["lw"] * 1.1, zorder=5)

    pts_x, pts_y = list(x), list(y)
    if alternatives:
        for fam, (marker, _) in ALT_MARKER.items():
            m = alternatives["families"][fam]
            ax.scatter([m["C_s_mean"]], [m["C_l_mean"]], s=fs["pt"] * 1.6, marker=marker, facecolor="none",
                       edgecolor="#555555", lw=fs["lw"], zorder=4)
            pts_x.append(m["C_s_mean"])
            pts_y.append(m["C_l_mean"])

    px, py = np.ptp(pts_x), np.ptp(pts_y)
    ax.set_xlim(min(pts_x) - 0.10 * px, max(pts_x) + fs.get("xpad_right", 0.18) * px)   # room for the mu = inf label
    ax.set_ylim(min(pts_y) - 0.14 * py, max(pts_y) + 0.16 * py)
    ax.set_xlabel(XLABEL, fontsize=fs["axis"])
    ax.set_ylabel(YLABEL.replace(" with ", " with\n") if fs.get("wrap_ylabel") else YLABEL, fontsize=fs["axis"])
    ax.tick_params(labelsize=fs["tick"])
    if fs["title"]:
        ax.set_title("the regularization path", loc="left", fontsize=fs["title"], pad=6)

    if legend:
        handles = [Line2D([], [], ls="", marker="o", color="black", ms=np.sqrt(fs["pt"]), label="wins (at least 4/5)" if fs.get("short_legend") else "wins (at least 4/5 seeds)"),
                   Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=np.sqrt(fs["pt"]),
                          mew=fs["lw"], label="does not win")]
        if minimal:
            handles = []
        handles += [Line2D([], [], ls="", marker=m, mfc="none", mec="#333333", ms=np.sqrt(s) * 0.8,
                           mew=fs["lw"] * 1.1, label=lab)
                    for (m, _), lab, s in zip(RULE_MARKER.values(), rule_labels, fs["rule"])]
        if alternatives:
            handles += [Line2D([], [], ls="", label=" ")]
            handles += [Line2D([], [], ls="", marker=m, mfc="none", mec="#555555", ms=np.sqrt(fs["pt"] * 1.6),
                               mew=fs["lw"], label=lab) for m, lab in ALT_MARKER.values()]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                      fontsize=fs["legend"], handletextpad=0.4, labelspacing=0.35, borderaxespad=0.0)
        else:
            ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=fs["legend"],
                      handletextpad=0.4, labelspacing=0.35, borderaxespad=0.3)

    fig.canvas.draw()
    # direct labels: mu = 0, 1/3, 1, 3, inf on the path (+ the alternatives, if drawn)
    labelled = {0.0, 1.0} if minimal else LABELLED_ALPHAS
    anchors = [(x[i], y[i]) for i, a in enumerate(alphas) if a in labelled]
    texts = [_mu_text(path[i]) for i, a in enumerate(alphas) if a in labelled]
    avoid = np.vstack([np.column_stack([pts_x, pts_y]), curve[::8]])   # points and the path curve
    # the rule markers are larger than the points: keep labels off their outlines too
    px_per_pt = fig.dpi / 72
    ring = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for xy, size in rule_at:
        c = ax.transData.transform(xy)
        rad = 0.75 * np.sqrt(size) * px_per_pt
        disp = c + rad * np.column_stack([np.cos(ring), np.sin(ring)])
        avoid = np.vstack([avoid, ax.transData.inverted().transform(disp)])
    # nearest free spot first; labels pushed farther than 1 step get a thin leader line
    leg = ax.get_legend()
    blocked = [leg.get_window_extent(fig.canvas.get_renderer())] if leg is not None else []
    _place_labels(fig, ax, anchors, texts, fs, avoid, fs["offset"], mults=(1, 2, 3, 4, 5, 6), leader=True,
                  blocked=blocked)
    _check_legend_clear(fig, ax)


def _check_legend_clear(fig, ax):
    """Fail loudly if the legend box overlaps a direct label or a plotted point."""
    leg = ax.get_legend()
    if leg is None:
        return
    r = fig.canvas.get_renderer()
    lb = leg.get_window_extent(r)
    for t in ax.texts:
        if t.get_window_extent(r).overlaps(lb):
            raise RuntimeError(f"legend overlaps label {t.get_text()!r}")
    for coll in ax.collections:
        P = ax.transData.transform(coll.get_offsets())
        if np.any((P[:, 0] > lb.x0) & (P[:, 0] < lb.x1) & (P[:, 1] > lb.y0) & (P[:, 1] < lb.y1)):
            raise RuntimeError("legend overlaps a point")


# --------------------------------------------------------------------------- #
# thumbnails
# --------------------------------------------------------------------------- #
def draw_thumbnails(fig, cells, maps, data, labels, fs, captions=True):
    parent, sub, tiny = labels
    by_alpha = {p["alpha"]: p for p in data["path"]}
    for cell, a in zip(cells[:5], THUMB_ALPHAS):
        ax = fig.add_subplot(cell)
        Y = maps[a][0]
        draw_map(ax, Y, sub, tiny, parent, s_pt=fs["thumb_s"], s_tiny=fs["thumb_tiny"], circles=True,
                 lw=fs["thumb_lw"])
        m = by_alpha[a]["per_seed"]["0"]
        ax.set_title(mu_tex(by_alpha[a]["mu_label"]), loc="left", fontsize=fs["thumb_title"],
                     pad=fs.get("title_pad", 3))
        if not captions:
            continue
        sep = "\n" if fs is REPORT or fs.get("thumb_wrap") else " · "
        ax.text(0.0, -0.03, f"gap {m['gap_ratio_mean']:.2f}{sep}mixing {round(6 * m['subcluster_mixing'])}/6",
                transform=ax.transAxes, ha="left", va="top", fontsize=fs["thumb_text"], color=MUTED,
                linespacing=1.05)
    ax = fig.add_subplot(cells[5])
    ax.axis("off")
    ms = fs.get("thumb_ms", 5 if fs is SLIDE else 3.5)
    ax.legend(handles=legend_handles(ms, ms + 1.5, tiny_face="white", tiny_mew=fs.get("thumb_legend_mew", 0.6)),
              loc="center left", frameon=False,
              fontsize=fs.get("thumb_legend", fs["thumb_text"] + (0 if fs is REPORT else 1)),
              handletextpad=0.3, labelspacing=0.5,
              **(dict(handlelength=0.8, borderaxespad=0.0, borderpad=0.1) if fs.get("short_legend") else {}))


def path_figure(data, maps, labels, report=False, beamer=False, minimal=True):
    """minimal (default): no gap / mixing captions under the maps; the path shows only the curve and the
    balanced, chord and L-curve corner markers."""
    fs = BEAMER if beamer else REPORT if report else SLIDE
    size = (5.4, 2.5) if beamer else (6.3, 2.8) if report else (12, 5.4)
    fig = plt.figure(figsize=size)
    if beamer:
        gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.02], left=0.115, right=0.995, top=0.93,
                      bottom=0.165, wspace=0.09)
        inner = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1], wspace=0.10, hspace=0.35 if minimal else 0.75)
    elif report:
        gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 0.95], left=0.105, right=0.995, top=0.91,
                      bottom=0.17, wspace=0.12)
        inner = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1], wspace=0.10, hspace=0.30 if minimal else 0.62)
    else:
        gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.0], left=0.065, right=0.995, top=0.92,
                      bottom=0.11, wspace=0.10)
        inner = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1], wspace=0.08, hspace=0.20 if minimal else 0.32)
    ax = fig.add_subplot(gs[0])
    draw_thumbnails(fig, [inner[i // 3, i % 3] for i in range(6)], maps, data, labels, fs, captions=not minimal)
    draw_path(fig, ax, data, fs, minimal=minimal)
    return fig


def make_path_figures(data, maps, labels):
    for name, report in [("fig05a_regularization_path", False), ("fig05a_regularization_path_report", True)]:
        fig = path_figure(data, maps, labels, report=report)
        save(fig, OUT / name)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# alternatives
# --------------------------------------------------------------------------- #
def _counts(m, short=False):
    tiny = "tiny kept" if short else "tiny groups kept"      # short: Beamer panels are 1.1 in wide
    return f"{tiny}: {m['n_tiny_groups_kept']}/5 · A/B separated: {m['n_AB_separated']}/5"


def alternatives_figure(alt, alt_maps, path, path_maps, labels, title, report=False, beamer=False):
    parent, sub, tiny = labels
    g = alt["shown_gamma"]
    fams = alt["families"]
    by_alpha = {p["alpha"]: p for p in path["path"]}
    third = ("K = 10,|PCA init", alt_maps["pca"][0], fams["pca"])
    # a warm start without early exaggeration that separates A/B replaces the PCA-init panel
    for f, ttl in [("warm300_noee", "K = 10,|warm start,|no early exag."),
                   ("warm300raw_noee", "K = 10,|warm start (own scale),|no early exag.")]:
        if fams[f]["n_AB_separated"] >= 4:
            third = (ttl, alt_maps[f][0], fams[f])
            break
    panels = [("K = 10", path_maps[1.0][0], by_alpha[1.0]),
              (rf"K = 10,|exaggeration|$\gamma$ = {g}|(same strength|as $\mu$ = 1)", alt_maps[f"exag{g}"][0],
               fams[f"exag{g}"]),
              third,
              ("K = 10,|warm start|(K = 300 map)", alt_maps["warm300"][0], fams["warm300"]),
              (r"multiscale,|$\mu$ = 1", path_maps[0.5][0], by_alpha[0.5])]
    # titles: "|" marks the allowed line breaks; each title is filled greedily into its panel width
    # (+ half the gap to the next panel). Slide titles at 10.5 pt: the warm-start title then fits one line.
    if beamer:                           # real size on a 16:9 Beamer slide; the slide has the title
        fig, axes = plt.subplots(1, 5, figsize=(5.6, 2.0))
        fig.subplots_adjust(left=0.003, right=0.997, top=0.665, bottom=0.265, wspace=0.07)
        fs_title, fs_text, fs_sup, s_pt, s_tiny, lw = 9, 8, None, 0.3, 2.2, 0.25
        title = None
    elif report:
        fig, axes = plt.subplots(1, 5, figsize=(6.3, 1.9))
        fig.subplots_adjust(left=0.005, right=0.995, top=0.66, bottom=0.25, wspace=0.08)
        fs_title, fs_text, fs_sup, s_pt, s_tiny, lw = 8, 8, 9, 0.5, 3.5, 0.3
    else:
        fig, axes = plt.subplots(1, 5, figsize=(12, 4))
        fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.20, wspace=0.06)
        fs_title, fs_text, fs_sup, s_pt, s_tiny, lw = 10.5, 10.5, 15, 2.5, 14, 0.5
    r = fig.canvas.get_renderer()
    for ax, (ttl, Y, m) in zip(axes, panels):
        draw_map(ax, Y, sub, tiny, parent, s_pt=s_pt, s_tiny=s_tiny, circles=True, lw=lw)
        _fill_title(ax, ttl.split("|"), fs_title, r, slack=1 + 0.5 * fig.subplotpars.wspace)
        c = ax.text(0.0, -0.03, _counts(m, short=beamer), transform=ax.transAxes, ha="left", va="top", fontsize=fs_text,
                    color=MUTED, linespacing=1.05)
        _wrap_to(fig, ax, c, r, sep=" · ", keep_sep=False)   # two lines, no dangling dot
    if title:
        fig.suptitle(title, x=0.005, ha="left", fontsize=fs_sup, y=0.985)
    ms = 3 if beamer else 3.5 if report else 5
    fig.legend(handles=legend_handles(ms, ms + 1.5, tiny_face="white", tiny_mew=0.5 if beamer else 0.6),
               loc="lower center", ncol=3,
               fontsize=fs_text, frameon=False, bbox_to_anchor=(0.5, -0.01 if report or beamer else 0.0),
               handletextpad=0.3, columnspacing=1.4)
    return fig


def _fill_title(ax, segments, fontsize, r, slack=1.0):
    """Set a left-aligned title from segments, joining them greedily on one line while the line fits
    slack x the axes width; otherwise start a new line."""
    width = slack * ax.get_window_extent(r).width
    t = ax.set_title("", loc="left", fontsize=fontsize, pad=3)
    lines = [segments[0]]
    for seg in segments[1:]:
        t.set_text(lines[-1] + " " + seg)
        if t.get_window_extent(r).width <= width:
            lines[-1] += " " + seg
        else:
            lines.append(seg)
    t.set_text("\n".join(lines))
    return t


def _wrap_to(fig, ax, t, r, sep=" ", keep_sep=True):
    """Break text t (at sep, nearest the middle) if it is wider than its axes; keep_sep leaves the
    separator's punctuation at the end of the first line."""
    if t.get_window_extent(r).width <= ax.get_window_extent(r).width:
        return
    s = t.get_text()
    parts = s.split(sep)
    if len(parts) < 2:
        return
    best = min(range(1, len(parts)), key=lambda k: abs(len(sep.join(parts[:k])) - len(sep.join(parts[k:]))))
    head = sep.join(parts[:best]) + (sep.rstrip() if keep_sep and sep.strip() else "")
    t.set_text(head + "\n" + sep.join(parts[best:]).lstrip())


def exaggeration_figure(alt, alt_maps, labels, seeds=(0, 1, 2, 3)):
    parent, sub, tiny = labels
    gammas = alt["gammas"]
    fig, axes = plt.subplots(len(gammas), len(seeds), figsize=(12, 9.6))
    for r_, g in enumerate(gammas):
        for c, s in enumerate(seeds):
            ax = axes[r_, c]
            draw_map(ax, alt_maps[f"exag{g}"][s], sub, tiny, parent, s_pt=2.5, s_tiny=14, circles=True, lw=0.5)
            m = alt["families"][f"exag{g}"]["per_seed"][str(s)]
            ax.text(0.0, -0.025, f"gap {m['gap_ratio_mean']:.2f} · mixing {round(6 * m['subcluster_mixing'])}/6",
                    transform=ax.transAxes, ha="left", va="top", fontsize=10.5, color=MUTED)
            if r_ == 0:
                ax.set_title(f"seed {s}", loc="left", fontsize=13, pad=4)
            if c == 0:
                ax.text(-0.06, 0.5, rf"$\gamma$ = {g}", transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=13, color=TEXT)
    fig.suptitle(r"t-SNE K = 10 with exaggeration $\gamma$ for the whole run (= penalty $\mu$ = $\gamma$ $-$ 1 "
                 "on the small-scale attraction)", x=0.04, ha="left", fontsize=15)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.91, bottom=0.07, wspace=0.05, hspace=0.16)
    fig.legend(handles=legend_handles(5, 6, tiny_face="white"), loc="lower center", ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.005))
    return fig


def path_with_alternatives_figure(path, alt):
    """The path with the alternatives' seed means; PCA init and the warm starts land on top of the
    K = 10 end, so a zoom inset separates them."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.subplots_adjust(left=0.08, right=0.68, top=0.92, bottom=0.12)
    draw_path(fig, ax, path, SLIDE, alternatives=alt)
    fams = alt["families"]
    near = [f for f in ALT_MARKER if not f.startswith("exag")]
    zx = [fams[f]["C_s_mean"] for f in near] + [p["C_s_mean"] for p in path["path"] if p["alpha"] >= 0.9]
    zy = [fams[f]["C_l_mean"] for f in near] + [p["C_l_mean"] for p in path["path"] if p["alpha"] >= 0.9]
    zx0, zx1 = min(zx) - 0.006, max(zx) + 0.006
    zy0, zy1 = min(zy) - 0.025, max(zy) + 0.025
    ins = ax.inset_axes([0.075, 0.05, 0.20, 0.25])
    f_s, f_l, *_ = path_interpolants(path["path"])
    aa = np.linspace(0.85, 1, 400)
    ins.plot(f_s(aa), f_l(aa), color="#6b6b6b", lw=SLIDE["lw"], zorder=2)
    for p in path["path"]:
        if p["alpha"] >= 0.85:
            ins.scatter([p["C_s_mean"]], [p["C_l_mean"]], s=SLIDE["pt"], zorder=4, lw=SLIDE["lw"],
                        facecolor="black" if p["wins"] else "white", edgecolor="black")
            ins.annotate(_mu_text(p), (p["C_s_mean"], p["C_l_mean"]), xytext=(-6, 0), textcoords="offset points",
                         ha="right", va="center", fontsize=9, color=TEXT)
    for f in near:
        m = fams[f]
        ins.scatter([m["C_s_mean"]], [m["C_l_mean"]], s=SLIDE["pt"] * 1.6, marker=ALT_MARKER[f][0],
                    facecolor="none", edgecolor="#555555", lw=SLIDE["lw"], zorder=5)
    ins.set_xlim(zx0 - 0.014, zx1)          # room on the left for the mu labels
    ins.set_ylim(zy0, zy1)
    ins.tick_params(labelsize=7, length=2, pad=1)
    for sp in ins.spines.values():
        sp.set_edgecolor(MUTED)
        sp.set_linewidth(0.6)
    ax.indicate_inset_zoom(ins, edgecolor=MUTED, alpha=0.8, lw=0.6)
    return fig


def make_alternative_figures(alt, alt_maps, labels):
    from multiscale.data.two_groups_tiny import make_two_groups_tiny
    from multiscale.figures.fig05_regularization_path import path_maps
    path = json.load(open(METRICS_FILE))["path"]
    X, *_ = make_two_groups_tiny()
    pmaps = path_maps(X, labels)
    fams = alt["families"]
    # title: if no alternative (exaggeration, PCA init, any warm start) separates A/B on >= 4/5 seeds,
    # only the penalty in the loss (multiscale) does
    claim = not any(m["n_AB_separated"] >= 4 for m in fams.values())
    title = "only a penalty in the loss fixes A/B" if claim else "ways to regularize"
    alt["title_claim_holds"] = claim
    for name, report in [("fig05b_alternatives", False), ("fig05b_alternatives_report", True)]:
        fig = alternatives_figure(alt, alt_maps, {"path": path["path"]}, pmaps, labels, title, report=report)
        save(fig, OUT / name)
        plt.close(fig)
    fig = exaggeration_figure(alt, alt_maps, labels)
    save(fig, OUT / "fig05_exaggeration")
    plt.close(fig)
    fig = path_with_alternatives_figure(path, alt)
    save(fig, OUT / "fig05_path_with_alternatives")
    plt.close(fig)
    print(f"fig05b title: {title!r} (claim holds: {claim})")
    return title, claim


if __name__ == "__main__":
    from multiscale.figures.fig05_alternatives import alternative_maps
    from multiscale.data.two_groups_tiny import make_two_groups_tiny
    from multiscale.figures.fig05_regularization_path import path_maps
    d = json.load(open(METRICS_FILE))
    X, *labels = make_two_groups_tiny()
    make_path_figures(d["path"], path_maps(X, labels), labels)
    make_alternative_figures(d["alternatives"], alternative_maps(X, labels), labels)

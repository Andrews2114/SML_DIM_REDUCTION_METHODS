"""Fig. 08 — over- vs underfitting as maps (a bias-variance picture), Beamer slide 5.4 x 3.0 in.

Cached fig01 embeddings only (fig01_runs.json, openTSNE defaults, random init): top row K = 10, bottom
row K = 300, seeds 0, 1, 3 (cached seeds 0-4; seed 2 lays out group A as the mirror image of
group B's orientation, a distance-preserving symmetry that one global Procrustes cannot undo, so the
row shows three runs of the same chirality). Every map is centred, scaled to unit Frobenius norm and rotated / reflected
onto the seed-0 map of its row (orthogonal Procrustes on all points), so differences between runs are
real, not rotations. The three maps of a row share their axis limits.
Printed: Procrustes disparity (scipy.spatial.procrustes, sum of squared differences after the optimal
similarity transform of two unit-norm configurations) for each pair of runs in each row.

Run from the repository root:
    python -m multiscale.figures.fig08_bias_variance_maps
"""

from itertools import combinations

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import procrustes

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import fig01_perplexity_dilemma as f1
from multiscale.figures.fig01_perplexity_dilemma import draw_map, legend_handles
from multiscale.figures.fig06_tuning_robustness import check
from multiscale.figures.style import plt, save

OUT = f1.OUT
# K, seeds, row label (two lines), colour, takeaway (two lines)
ROWS = [(10, [0, 1, 2], "small K = 10", "overfitting", "#2A3A8F", ("different map each run", "high variance")),
        (300, [0, 1, 3], "large K = 300", "underfitting", "#B8622F", ("same map each run", "high bias"))]

# layout in inches; fonts in pt
W, H = 5.4, 3.0
LABEL_PAD = 0.08        # row labels end this far left of the maps; the label column fits the widest line
RIGHT = 0.02
TOP = 0.20              # column titles
BOTTOM = 0.27           # legend
GAP_X, GAP_Y = 0.06, 0.08
FS_TITLE, FS_LEGEND = 9, 8
FS_LABEL, FS_SUB, FS_INFO = 11, 10, 9          # row label: "small K = 10", "overfitting", takeaway
LINE = 1.28                                    # line height / font size
TEXT_INFO = "#2a2a2a"
S_PT, S_TINY, LW_TINY = 3, 8, 0.4


def load_maps():
    store = f1._load_runs(f1._run_config())
    maps = {}
    for K, seeds, *_ in ROWS:
        keys = [f"K{K}_seed{s}_random" for s in seeds]
        missing = [k for k in keys if k not in store["runs"]]
        if missing:
            raise RuntimeError(f"not in fig01_runs.json: {missing} (this figure makes no new t-SNE runs)")
        maps[K] = [np.array(store["runs"][k]["Y"]) for k in keys]
    return maps


def normalise(Y):
    Z = Y - Y.mean(0)
    return Z / np.linalg.norm(Z)


def align_row(Ys):
    """Centre + unit norm; runs 2, 3 rotated / reflected onto run 1 (orthogonal Procrustes)."""
    ref = normalise(Ys[0])
    out = [ref]
    for Y in Ys[1:]:
        Z = normalise(Y)
        R, _ = orthogonal_procrustes(Z, ref)
        out.append(Z @ R)
    return out


def disparities(Ys):
    return {f"run {i + 1} vs run {j + 1}": float(procrustes(Ys[i], Ys[j])[2])
            for i, j in combinations(range(len(Ys)), 2)}


def _row_limits(Zs, box_w, box_h, pad=0.04):
    """Equal-aspect limits that hold all maps of the row and fill a box_w x box_h box."""
    P = np.vstack(Zs)
    lo, hi = P.min(0), P.max(0)
    c, span = (lo + hi) / 2, (hi - lo) * (1 + 2 * pad)
    if span[0] / span[1] < box_w / box_h:
        span[0] = span[1] * box_w / box_h
    else:
        span[1] = span[0] * box_h / box_w
    return (c[0] - span[0] / 2, c[0] + span[0] / 2), (c[1] - span[1] / 2, c[1] + span[1] / 2)


def _label_lines(line1, line2, colour, info):
    """(text, size, colour, style, extra space above in pt) for one row's label block."""
    return [(line1, FS_LABEL, colour, "normal", 0), (line2, FS_SUB, colour, "italic", 0),
            (info[0], FS_INFO, TEXT_INFO, "normal", 5), (r"$\Rightarrow$ " + info[1], FS_INFO, TEXT_INFO, "normal", 0)]


def figure(aligned, labels):
    parent, sub, tiny = labels
    fig = plt.figure(figsize=(W, H))
    blocks = [_label_lines(line1, line2, colour, info) for _, _, line1, line2, colour, info in ROWS]
    r_ = fig.canvas.get_renderer()
    widest = 0.0
    for block in blocks:
        for text, size, _, style, _ in block:
            t = fig.text(0, 0, text, fontsize=size, style=style)
            widest = max(widest, t.get_window_extent(r_).width / fig.dpi)
            t.remove()
    label_w = 0.04 + widest + LABEL_PAD
    box_w = (W - label_w - RIGHT - 2 * GAP_X) / 3
    box_h = (H - TOP - BOTTOM - GAP_Y) / 2
    for r, (K, seeds, *_) in enumerate(ROWS):
        y0 = H - TOP - (r + 1) * box_h - r * GAP_Y
        xlim, ylim = _row_limits(aligned[K], box_w, box_h)
        for c, Z in enumerate(aligned[K]):
            x0 = label_w + c * (box_w + GAP_X)
            ax = fig.add_axes([x0 / W, y0 / H, box_w / W, box_h / H])
            draw_map(ax, Z, sub, tiny, parent, s_pt=S_PT, s_tiny=S_TINY, lw=LW_TINY, rasterized=False)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            if r == 0:
                ax.set_title(f"run {c + 1}", fontsize=FS_TITLE, loc="left", pad=3)
        # label block, centred on the row, right-aligned against the maps
        heights = [(size * LINE + extra) / 72 for _, size, _, _, extra in blocks[r]]
        y = y0 + box_h / 2 + sum(heights) / 2
        for (text, size, colour, style, extra), h in zip(blocks[r], heights):
            y -= extra / 72
            fig.text((label_w - LABEL_PAD) / W, y / H, text, fontsize=size, color=colour, style=style,
                     ha="right", va="top")
            y -= h - extra / 72
    grid_mid = (label_w + (W - RIGHT)) / 2 / W
    fig.legend(handles=legend_handles(3, 4, tiny_face="white", tiny_mew=LW_TINY + 0.2), loc="lower center",
               bbox_to_anchor=(grid_mid, 0.0), ncol=3, fontsize=FS_LEGEND, frameon=False, handletextpad=0.3,
               columnspacing=1.6, borderaxespad=0.15)
    return fig


def main():
    X, *labels = make_two_groups_tiny()
    maps = load_maps()
    aligned = {K: align_row(maps[K]) for K, *_ in ROWS}
    fig = figure(aligned, labels)
    name = "fig08_bias_variance_maps_slide"
    check(fig, name, min_pt=7.5)
    with plt.rc_context({"savefig.bbox": "standard"}):
        save(fig, OUT / name)
    plt.close(fig)
    print(f"{name}: {W} x {H} in")
    print("Procrustes disparity (scipy.spatial.procrustes: unit-norm configurations, optimal "
          "rotation/reflection + scale; 0 = identical up to similarity, 1 = unrelated)")
    for K, seeds, line1, line2, *_ in ROWS:
        d = disparities(maps[K])
        print(f"  {line1} ({line2}), seeds {seeds}: " + ", ".join(f"{k} {v:.3f}" for k, v in d.items())
              + f"; mean {np.mean(list(d.values())):.3f}")


if __name__ == "__main__":
    main()

"""Beamer versions (`<name>_slide.pdf/.png`) of fig01, fig02 (+ its map alone, all vector, for the
right half of a slide), fig03_rnx, fig05a and fig05b, drawn at
their real size on a 16:9 Beamer slide (text width 5.6 in). Plotting only: every embedding comes from
the run caches (out/fig0*_runs.json); no t-SNE is run (a missing run raises).

Text: tick labels and captions 8 pt, axis labels and panel titles 9 pt, nothing below 7.5 pt (checked).
The PDFs are saved at exactly the stated size (no tight bbox), after checking that nothing is
drawn outside the figure.

Run from the repository root:
    python -m multiscale.figures.make_slides
"""

import json

import numpy as np
from matplotlib.text import Text

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import fig01_perplexity_dilemma as f1
from multiscale.figures import fig02_multiscale as f2
from multiscale.figures import fig03_rnx as f3
from multiscale.figures import fig05_plots as f5
from multiscale.figures import fig05_regularization_path as f5p
from multiscale.figures.style import plt, save

OUT = f1.OUT
MIN_PT = 7.5


def _require(store, keys, name):
    missing = [k for k in keys if k not in store["runs"]]
    if missing:
        raise RuntimeError(f"{name}: runs missing from the cache (this script runs no t-SNE): {missing}")


def _visible_texts(fig):
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def save_slide(fig, name):
    """Check font sizes and that nothing sticks out of the figure, then save at the exact size."""
    small = sorted({(round(t.get_fontsize(), 2), t.get_text()[:30]) for t in _visible_texts(fig)
                    if t.get_fontsize() < MIN_PT})
    if small:
        raise RuntimeError(f"{name}: text below {MIN_PT} pt: {small}")
    r = fig.canvas.get_renderer()
    bb = fig.get_tightbbox(r)                              # inches
    w, h = fig.get_size_inches()
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > w + 0.005 or bb.y1 > h + 0.005:
        raise RuntimeError(f"{name}: drawn outside the {w} x {h} in figure: {bb}")
    with plt.rc_context({"savefig.bbox": "standard"}):
        save(fig, OUT / f"{name}_slide")
    plt.close(fig)
    sizes = sorted({round(t.get_fontsize(), 2) for t in _visible_texts(fig)})
    print(f"{name}_slide: {w} x {h} in, font sizes {sizes}")


def main():
    X, *labels = make_two_groups_tiny(seed=f1.DATA_SEED)
    parent, sub, tiny = labels

    # fig01: the shown seed of fig01_metrics.json, K = 10 and K = 300, random init
    m1 = json.load(open(OUT / "fig01_metrics.json"))
    seed, ks, kl = m1["shown_seed"], m1["K_small"], m1["K_large"]
    st1 = f1._load_runs(f1._run_config())
    keys = [f"K{ks}_seed{seed}_random", f"K{kl}_seed{seed}_random"]
    _require(st1, keys, "fig01")
    fig, _ = f1.dilemma_figure(np.array(st1["runs"][keys[0]]["Y"]), np.array(st1["runs"][keys[1]]["Y"]),
                               labels, ks, kl, beamer=True)
    save_slide(fig, "fig01_perplexity_dilemma")

    # fig02: sketch (exact affinities of one point, no t-SNE) + the shown multiscale map
    st2 = f2._load_runs(f2._run_config())
    key = f"alpha{f2.SHOWN_ALPHA}_seed{f2.SHOWN_SEED}"
    _require(st2, [key], "fig02")
    S = f2.sketch_data(X, parent, sub, tiny)
    fig = f2.multiscale_figure(S, np.array(st2["runs"][key]["Y"]), labels, beamer=True)
    save_slide(fig, "fig02_multiscale")
    fig = f2.map_slide_figure(np.array(st2["runs"][key]["Y"]), labels)     # right half, all vector
    save_slide(fig, "fig02_multiscale_map")

    # fig03_rnx: from fig03_metrics.json
    data = json.load(open(f3.METRICS_FILE))["rnx"]
    fig, ax = plt.subplots(figsize=(2.9, 2.4))
    fig.subplots_adjust(left=0.175, right=0.965, top=0.85, bottom=0.175)
    f3.draw_rnx(fig, ax, data, f3.BEAMER_FS)
    save_slide(fig, "fig03_rnx")

    # fig05a / fig05b: fig05_metrics.json + cached maps
    d5 = json.load(open(f5p.METRICS_FILE))
    st5 = f5p.load_store()
    _require(st5, [f"alpha{a}_seed{s}" for a in f5p.NEW_ALPHAS for s in f5p.SEEDS], "fig05a")
    pmaps = f5p.path_maps(X, labels)
    fig = f5.path_figure(d5["path"], pmaps, labels, beamer=True)
    save_slide(fig, "fig05a_regularization_path")

    from multiscale.figures.fig05_alternatives import FAMILIES, alternative_maps
    _require(st5, [f"{f}_seed{s}" for f in FAMILIES if f != "pca" for s in f5p.SEEDS], "fig05b")
    amaps = alternative_maps(X, labels)
    fig = f5.alternatives_figure(d5["alternatives"], amaps, {"path": d5["path"]["path"]}, pmaps, labels,
                                 None, beamer=True)
    save_slide(fig, "fig05b_alternatives")


if __name__ == "__main__":
    main()

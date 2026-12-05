"""Fig. 03 (report version): (a) R_NX(k) curves, (b) the loss trade-off, side by side.

Reads both sections of out/fig03_metrics.json (written by fig03_rnx and
fig03_loss_tradeoff); computes a section from the cached maps if it is missing.

Run from the repository root (after, or instead of, the two slide scripts):
    python -m multiscale.figures.fig03_evaluation_report
"""

import json

from multiscale.figures import fig03_loss_tradeoff as lt
from multiscale.figures import fig03_rnx as rnx
from multiscale.figures.fig02_multiscale import _caption
from multiscale.figures.style import plt, save

CAPTIONS = ("multiscale: highest AUC, but no map wins at every k",
            r"$\alpha$ moves the map along the trade-off between the two losses")
CAPTION_FS = 8


def load_sections():
    d = json.load(open(rnx.METRICS_FILE)) if rnx.METRICS_FILE.exists() else {}
    if "rnx" not in d or "loss" not in d:
        X, _, maps = rnx.load_maps()
        if "rnx" not in d:
            d["rnx"] = rnx.compute_rnx(X, maps)
            rnx.update_metrics("rnx", d["rnx"])
        if "loss" not in d:
            d["loss"] = lt.compute_losses(X, maps)
            rnx.update_metrics("loss", d["loss"])
    return d["rnx"], d["loss"]


def report_figure(rnx_data, loss_data):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.83, bottom=0.30, wspace=0.30)
    rnx.draw_rnx(fig, ax_a, rnx_data, rnx.REPORT_FS)
    lt.draw_tradeoff(fig, ax_b, loss_data, lt.REPORT_FS)
    # captions on one baseline below the lower of the two x labels
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y = min(inv.transform(ax.get_tightbbox(r))[0, 1] for ax in (ax_a, ax_b)) - 0.02
    for ax, text in zip((ax_a, ax_b), CAPTIONS):
        _caption(fig, ax, text, CAPTION_FS, y)
    return fig


def main():
    rnx_data, loss_data = load_sections()
    fig = report_figure(rnx_data, loss_data)
    save(fig, rnx.OUT / "fig03_evaluation_report")
    plt.close(fig)


if __name__ == "__main__":
    main()

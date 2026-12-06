"""Fig. 03b — the loss trade-off: every map scored by both single-scale t-SNE losses.

For each map (K = 10, K = 300, multiscale alpha = 1/4, 1/2, 3/4; seeds 0-4; cached
embeddings) with a dense exact Student-t Q (n = 932):

    C_s(Y) = KL(P_s || Q(Y)),   C_l(Y) = KL(P_l || Q(Y)),

P_s, P_l = the openTSNE affinities used for the embeddings (K_s = 10, K_l = 300; for the
single-scale maps openTSNE's TSNE builds exactly these matrices).
Identity check for the multiscale maps (alpha = weight on the small scale):

    KL(P_alpha || Q) - [alpha C_s + (1 - alpha) C_l] = -JS_alpha,
    JS_alpha = H(P_alpha) - alpha H(P_s) - (1 - alpha) H(P_l).

Run from the repository root:
    python -m multiscale.figures.fig03_loss_tradeoff
"""

import numpy as np
from matplotlib.text import Text

from multiscale.affinity import perplexity_affinities
from multiscale.figures import fig02_multiscale as f2
from multiscale.figures.fig03_rnx import MAPS, OUT, SEEDS, load_maps, update_metrics
from multiscale.figures.style import MUTED, TEXT, meaningful_grid, plt, save
from multiscale.metrics import entropy, kl_divergence, student_t_q

# order along the trade-off: alpha = 0 (the K = 300 map) ... alpha = 1 (the K = 10 map)
ORDER = ["K300", "alpha0.25", "alpha0.5", "alpha0.75", "K10"]
POINT_LABEL = {"K300": r"$\alpha$ = 0 (K = 300)", "alpha0.25": r"$\alpha$ = 1/4",
               "alpha0.5": r"$\alpha$ = 1/2", "alpha0.75": r"$\alpha$ = 3/4", "K10": r"$\alpha$ = 1 (K = 10)"}


def compute_losses(X, maps):
    P_s = perplexity_affinities(X, f2.K_S)
    P_l = perplexity_affinities(X, f2.K_L)
    H_s, H_l = entropy(P_s), entropy(P_l)
    out, identity = {}, {}
    for key, Ys in maps.items():
        alpha = MAPS[key][1]
        cs, cl = [], []
        for seed, Y in zip(SEEDS, Ys):
            Q = student_t_q(Y)
            cs.append(kl_divergence(P_s, Q))
            cl.append(kl_divergence(P_l, Q))
            if key.startswith("alpha"):
                P_a = (alpha * P_s + (1 - alpha) * P_l).tocsr()
                js = entropy(P_a) - alpha * H_s - (1 - alpha) * H_l
                lhs = kl_divergence(P_a, Q) - (alpha * cs[-1] + (1 - alpha) * cl[-1])
                identity[f"{key}_seed{seed}"] = {"lhs": lhs, "minus_JS": -js, "abs_diff": abs(lhs + js)}
        out[key] = {"description": MAPS[key][0], "alpha": alpha,
                    "C_s_per_seed": dict(zip(map(str, SEEDS), cs)), "C_l_per_seed": dict(zip(map(str, SEEDS), cl)),
                    "C_s_mean": float(np.mean(cs)), "C_l_mean": float(np.mean(cl)),
                    "C_s_sd": float(np.std(cs, ddof=1)), "C_l_sd": float(np.std(cl, ddof=1))}
    return {"definition": "C_s = KL(P_s || Q), C_l = KL(P_l || Q); Q dense Student-t over i != j; "
                          "KL sums over p_ij > 0; natural logs",
            "maps": out,
            "identity_check": {"statement": "KL(P_alpha||Q) - [alpha C_s + (1-alpha) C_l] = -JS_alpha, "
                                            "JS_alpha = H(P_alpha) - alpha H(P_s) - (1-alpha) H(P_l)",
                               "max_abs_diff": max(v["abs_diff"] for v in identity.values()),
                               "per_map": identity}}


# --------------------------------------------------------------------------- #
def _place_labels(fig, ax, anchors, texts, fs, avoid_xy, step, mults=(1, 2, 3), leader=False, blocked=()):
    """Put each label next to its anchor (data coords) at the first candidate offset whose box
    stays inside the axes and clears the other labels, the points, the connecting line and the
    display-space boxes in ``blocked`` (e.g. a legend)."""
    r = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    ax_box = ax.get_window_extent(r)
    pts = to_px(avoid_xy)
    line = to_px(np.array(anchors))
    seg = [np.linspace(line[i], line[i + 1], 40) for i in range(len(line) - 1)]
    line_pts = np.vstack(seg) if seg else np.empty((0, 2))
    placed = list(blocked)
    base = [(1, 1, "left", "bottom"), (1, -1, "left", "top"), (-1, 1, "right", "bottom"),
            (-1, -1, "right", "top"), (1.6, 0, "left", "center"), (-1.6, 0, "right", "center"),
            (0, 1.4, "center", "bottom"), (0, -1.4, "center", "top")]
    # nearest first: every direction at 1x the step, then 2x, then 3x
    cands = [(m * a * step, m * b * step, ha, va, m) for m in mults for a, b, ha, va in base]
    for (x, y), txt in zip(anchors, texts):
        for dx, dy, ha, va, m in cands:
            arrow = (dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3)
                     if leader and m > 1 else None)
            t = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fs["label"], color=TEXT, zorder=6, arrowprops=arrow)
            t.update_positions(r)                                    # place the text at its offset
            bb = Text.get_window_extent(t, r).expanded(1.08, 1.15)   # the text only, not its leader
            inside = (bb.x0 >= ax_box.x0 and bb.x1 <= ax_box.x1 and bb.y0 >= ax_box.y0 and bb.y1 <= ax_box.y1)
            hit = lambda P: len(P) and np.any((P[:, 0] > bb.x0) & (P[:, 0] < bb.x1) & (P[:, 1] > bb.y0) & (P[:, 1] < bb.y1))
            if inside and not hit(pts) and not hit(line_pts) and not any(bb.overlaps(o) for o in placed):
                placed.append(bb)
                break
            t.remove()
        else:
            raise RuntimeError(f"no free spot for label {txt!r}")


def draw_tradeoff(fig, ax, data, fs):
    maps = data["maps"]
    xs = {k: np.array(list(maps[k]["C_s_per_seed"].values())) for k in ORDER}
    ys = {k: np.array(list(maps[k]["C_l_per_seed"].values())) for k in ORDER}
    mx = [maps[k]["C_s_mean"] for k in ORDER]
    my = [maps[k]["C_l_mean"] for k in ORDER]
    meaningful_grid(ax)
    for k in ORDER:
        ax.scatter(xs[k], ys[k], s=fs["dot"], color="#b5b5b5", lw=0, zorder=3)
    ax.plot(mx, my, color="#6b6b6b", lw=fs["lw"], zorder=2)
    ax.scatter(mx, my, s=fs["mean"], color="black", lw=0, zorder=4)

    allx = np.concatenate(list(xs.values()))
    ally = np.concatenate(list(ys.values()))
    px, py = np.ptp(allx), np.ptp(ally)
    ax.set_xlim(allx.min() - 0.12 * px, allx.max() + 0.08 * px)
    ax.set_ylim(ally.min() - 0.16 * py, ally.max() + 0.16 * py)
    ax.set_xlabel(r"$C_s$: mismatch with small-scale neighbours", fontsize=fs["axis"])
    ylab = r"$C_\ell$: mismatch with large-scale neighbours"
    ax.set_ylabel(ylab.replace(" with ", " with\n") if fs.get("wrap_ylabel") else ylab, fontsize=fs["axis"])
    ax.tick_params(labelsize=fs["tick"])
    ax.set_title("each map trades one scale against the other", loc="left", fontsize=fs["title"],
                 pad=fs.get("title_pad", 6))

    # "better": small muted arrow towards the lower-left corner
    ax.annotate("", xy=(0.04, 0.05), xytext=(0.15, 0.17), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(0.155, 0.175, "better", transform=ax.transAxes, ha="left", va="bottom", fontsize=fs["better"],
            color=MUTED)

    fig.canvas.draw()
    avoid = np.column_stack([np.concatenate([allx, mx]), np.concatenate([ally, my])])
    _place_labels(fig, ax, list(zip(mx, my)), [POINT_LABEL[k] for k in ORDER], fs, avoid, fs["offset"])


SLIDE_FS = dict(title=15, axis=12.5, tick=10.5, label=12, better=11, dot=22, mean=55, lw=1.0, offset=7)
REPORT_FS = dict(title=8.5, axis=7, tick=6, label=6.5, better=6, dot=5, mean=14, lw=0.6, offset=3.5,
                 wrap_ylabel=True, title_pad=11)   # title_pad as fig03_rnx.REPORT_FS: titles align


def main():
    X, labels, maps = load_maps()
    data = compute_losses(X, maps)
    update_metrics("loss", data)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.91, bottom=0.12)
    draw_tradeoff(fig, ax, data, SLIDE_FS)
    save(fig, OUT / "fig03_loss_tradeoff")
    plt.close(fig)

    print(f"{'map':>10} | {'C_s mean':>9} {'C_l mean':>9}")
    for k in ORDER:
        m = data["maps"][k]
        print(f"{k:>10} | {m['C_s_mean']:9.4f} {m['C_l_mean']:9.4f}")
    print(f"identity check: max |KL(P_a||Q) - [a C_s + (1-a) C_l] + JS_a| = "
          f"{data['identity_check']['max_abs_diff']:.2e}")


if __name__ == "__main__":
    main()

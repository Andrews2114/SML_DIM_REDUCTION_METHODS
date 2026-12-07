"""Numerical-results figures from the tuning grid (run scripts/tune.py first).

  figures/results_metrics     three panels (local L, global G, balanced score min(L', G')), one group
                              of bars per dataset: perplexity 30 (default), best single perplexity,
                              best multiscale. Bars are means over seeds, whiskers one standard deviation.
  figures/results_tradeoff    L against G for every configuration, one panel per dataset: the single
                              perplexities as a connected curve, the multiscale configurations as dots,
                              the selected ones circled. Multiscale "wins" where it sits above the curve.
  results/results_table.tex   the selected configurations and their scores, as a LaTeX table.

Usage: python scripts/plot_results.py [--res results] [--fig figures]
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from style import plt, BLUE, ORANGE, GREY, MUTED, NAMES


def runs_for(runs, name, config):
    return runs[(runs.dataset == name) & (runs.config == config)]


def balanced(runs_d, summ_d):
    """Per-seed min(L', G'), rescaled with the singles' range of the means (as in tune.py)."""
    s = summ_d[summ_d.kind == "single"]
    r = runs_d.copy()
    for c in ("L", "G"):
        lo, hi = s[c].min(), s[c].max()
        r[c + "r"] = (r[c] - lo) / (hi - lo)
    return np.minimum(r.Lr, r.Gr)


def metrics_figure(runs, summ, best, out):
    datasets = [d for d in NAMES if d in best]
    methods = [("perplexity 30 (default)", GREY, lambda d: "K=30"),
               ("best single perplexity", BLUE, lambda d: best[d]["single"]["config"]),
               ("best multiscale", ORANGE, lambda d: best[d]["multiscale"]["config"])]
    panels = [("Local structure  $L$", "L"), ("Global structure  $G$", "G"),
              ("Balanced score  $\\min(L', G')$", "score")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    x = np.arange(len(datasets)); w = 0.26
    for ax, (title, col) in zip(axes, panels):
        for j, (lab, colr, cfg) in enumerate(methods):
            m, e = [], []
            for d in datasets:
                r = runs_for(runs, d, cfg(d))
                v = balanced(r, summ[summ.dataset == d]) if col == "score" else r[col]
                m.append(v.mean()); e.append(v.std())
            ax.bar(x + (j - 1) * w, m, w * 0.92, color=colr, label=lab, zorder=2)
            ax.errorbar(x + (j - 1) * w, m, yerr=e, fmt="none", ecolor="#444444", elinewidth=0.8,
                        capsize=2, zorder=3)
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xticks(x); ax.set_xticklabels([NAMES[d] for d in datasets], fontsize=8.5)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1.05 if col != "score" else max(1.05, ax.get_ylim()[1]))
    axes[0].set_ylabel("Spearman / neighbour purity")
    axes[2].set_ylabel("1 = as good as the best single $K$ on both")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), fontsize=10.5)
    fig.tight_layout()
    style.save(fig, os.path.join(out, "results_metrics"))
    plt.close(fig)


def tradeoff_figure(summ, best, out):
    datasets = [d for d in NAMES if d in best]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.0 * len(datasets), 3.4))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, datasets):
        t = summ[summ.dataset == d]
        s = t[t.kind == "single"].sort_values("K"); m = t[t.kind == "multiscale"]
        ax.grid(True, axis="both")
        ax.scatter(m.G, m.L, s=16, color=ORANGE, alpha=0.45, lw=0, label="multiscale configurations", zorder=2)
        ax.plot(s.G, s.L, "-o", color=BLUE, ms=4, lw=1.5, label="single perplexities", zorder=3)
        for _, r in s.iterrows():
            ax.annotate("%d" % r.K, (r.G, r.L), xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK_)
        for kind, c in (("single", BLUE), ("multiscale", ORANGE)):
            b = best[d][kind]
            ax.scatter(b["G"], b["L"], s=90, facecolor="none", edgecolor=c, lw=1.6, zorder=4)
        ax.set_title(NAMES[d].replace("\n", " "), fontsize=10.5, loc="left")
        ax.set_xlabel("global $G$")
    axes[0].set_ylabel("local $L$")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK_, ms=9)); l.append("selected (best score)")
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), fontsize=10)
    fig.tight_layout()
    style.save(fig, os.path.join(out, "results_tradeoff"))
    plt.close(fig)


INK_ = style.INK


def fmt_cfg(b, kind):
    if kind == "single":
        return "$K=%d$" % b["K"]
    return "$K_s=%d,\\ K_\\ell=%d,\\ \\alpha=%g$" % (b["K_s"], b["K_l"], b["alpha"])


def table(best, res):
    lines = ["\\begin{tabular}{l l c c l c c}", "\\toprule",
             "& \\multicolumn{3}{c}{best single} & \\multicolumn{3}{c}{best multiscale} \\\\",
             "dataset & & $L$ & $G$ & & $L$ & $G$ \\\\", "\\midrule"]
    for d in NAMES:
        if d not in best: continue
        s, m = best[d]["single"], best[d]["multiscale"]
        lines.append("%s & %s & %.2f & %.2f & %s & %.2f & %.2f \\\\" % (
            NAMES[d].replace("\n", " "), fmt_cfg(s, "single"), s["L"], s["G"], fmt_cfg(m, "multi"), m["L"], m["G"]))
    lines += ["\\bottomrule", "\\end{tabular}"]
    path = os.path.join(res, "results_table.tex")
    open(path, "w").write("\n".join(lines) + "\n")
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results")
    ap.add_argument("--fig", default="figures")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    style.setup()
    runs = pd.read_csv(os.path.join(a.res, "tuning_runs.csv"))
    summ = pd.read_csv(os.path.join(a.res, "tuning_summary.csv"))
    best = json.load(open(os.path.join(a.res, "best_configs.json")))
    metrics_figure(runs, summ, best, a.fig)
    tradeoff_figure(summ, best, a.fig)
    table(best, a.res)


if __name__ == "__main__":
    main()

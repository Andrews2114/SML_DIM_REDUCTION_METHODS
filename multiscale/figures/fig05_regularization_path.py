"""Fig. 05a — multiscale t-SNE as regularized t-SNE: the regularization path and choosing mu.

    C_s + mu C_l = (1 + mu) C_alpha + const,   mu = (1 - alpha) / alpha,
    P_alpha = alpha P_s + (1 - alpha) P_l       (alpha = weight on the SMALL scale; K_s = 10, K_l = 300).

alpha = 1 <-> mu = 0 (the K = 10 map), alpha = 0 <-> mu = inf (the K = 300 map). The path uses
alpha in {0, .1, .2, .25, .3, .4, .42, .45, .47, .5, .6, .7, .75, .8, .9, 1}: cached maps (fig01: K = 10, 300;
fig02: alpha = 1/4, 1/2, 3/4) plus new multiscale runs (cached in out/fig05_runs.json).

Three rules choose mu on the seed-mean path in normalised losses (c_s, c_l):
balanced (closest to (0, 0)), chord (farthest from the line joining the ends), and the L-curve
corner (maximum curvature of (log C_s, log C_l) against log mu, smoothing spline, interior points).
Balanced and chord are also applied to a continuous path: the seed-mean C_s(alpha), C_l(alpha)
interpolated by monotone cubics (PCHIP) in alpha, optimum alpha* on a dense grid.

Run from the repository root:
    python -m multiscale.figures.fig05_regularization_path            # runs + metrics + figures
    python -m multiscale.figures.fig05_regularization_path --compute  # runs + metrics only
"""

import json
import os
import sys
import time
from fractions import Fraction
from inspect import signature
from pathlib import Path

import numpy as np
import openTSNE
from openTSNE import TSNE
from scipy.interpolate import PchipInterpolator, UnivariateSpline

from multiscale.affinity import mix_affinities, perplexity_affinities
from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures.fig01_perplexity_dilemma import _save_json
from multiscale.figures.fig03_rnx import load_maps as load_cached_maps
from multiscale.metrics import kl_divergence, metrics, student_t_q

OUT = Path(__file__).resolve().parent / "out"
RUNS_FILE = OUT / "fig05_runs.json"
METRICS_FILE = OUT / "fig05_metrics.json"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
DATA_SEED = 0
K_S, K_L = 10, 300
SEEDS = [0, 1, 2, 3, 4]
NEW_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.42, 0.45, 0.47, 0.6, 0.7, 0.8, 0.9]
PATH_ALPHAS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.42, 0.45, 0.47, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
WIN_SEEDS = 4                      # an alpha "wins" if >= 4 of 5 seeds win
NEAR_TIE = 0.01                    # report grid points within 1 % of a rule's best criterion
SPLINE_SIGMA = 0.01                # L-curve smoothing: s = n * sigma^2 (log units)
DENSE_N = 100001                   # continuous rules: alpha grid step 1e-5


# --------------------------------------------------------------------------- #
# run cache (shared with fig05_alternatives)
# --------------------------------------------------------------------------- #
def run_config():
    data_params = {k: v.default for k, v in signature(make_two_groups_tiny).parameters.items()}
    return {"data_params": data_params, "openTSNE": openTSNE.__version__, "K_s": K_S, "K_l": K_L,
            "tsne": "openTSNE defaults (random_state=seed) unless stated per run"}


def load_store():
    if RUNS_FILE.exists():
        with open(RUNS_FILE) as f:
            store = json.load(f)
        if store.get("config") == run_config():
            return store
        print(f"{RUNS_FILE.name}: settings changed, starting afresh", flush=True)
    return {"config": run_config(), "runs": {}}


def cached(store, key, fit, **meta):
    """Embedding for ``key``: from the cache, or computed by ``fit()`` and saved at once."""
    if key not in store["runs"]:
        t0 = time.time()
        Y = np.round(np.asarray(fit()), 4)
        store["runs"][key] = {**meta, "seconds": round(time.time() - t0, 1), "Y": Y.tolist()}
        _save_json(store, RUNS_FILE)
        print(f"  {key}: {store['runs'][key]['seconds']} s", flush=True)
    return np.array(store["runs"][key]["Y"])


_AFF = {}


def scale_affinities(X):
    """P_s, P_l (exact neighbours, deterministic), built once."""
    if not _AFF:
        _AFF["P_s"] = perplexity_affinities(X, K_S, n_jobs=N_JOBS)
        _AFF["P_l"] = perplexity_affinities(X, K_L, n_jobs=N_JOBS)
    return _AFF["P_s"], _AFF["P_l"]


def update_metrics(section, data):
    d = json.load(open(METRICS_FILE)) if METRICS_FILE.exists() else {}
    d[section] = data
    _save_json(d, METRICS_FILE)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def flags(m):
    tiny = m["tiny_purity"] >= 0.8 and m["gap_ratio_mean"] >= 1.8
    ab = m["parent_purity"] >= 0.98 and m["subcluster_mixing"] == 1.0
    return {"tiny_groups_kept": bool(tiny), "AB_separated": bool(ab), "wins": bool(tiny and ab)}


def map_metrics(Y, labels, P_s, P_l):
    m = metrics(Y, *labels)
    Q = student_t_q(Y)
    m.update({"C_s": kl_divergence(P_s, Q), "C_l": kl_divergence(P_l, Q)})
    m.update(flags(m))
    return m


def summarise(per_seed):
    """Seed means and win counts for one map family."""
    keys = ["C_s", "C_l", "tiny_purity", "gap_ratio_mean", "parent_purity", "subcluster_mixing"]
    out = {f"{k}_mean": float(np.mean([m[k] for m in per_seed.values()])) for k in keys}
    out.update({f"{k}_sd": float(np.std([m[k] for m in per_seed.values()], ddof=1)) for k in ("C_s", "C_l")})
    for f in ("tiny_groups_kept", "AB_separated", "wins"):
        out[f"n_{f}"] = int(sum(m[f] for m in per_seed.values()))
    return out


def mu_of(alpha):
    return np.inf if alpha == 0 else (1 - alpha) / alpha


def mu_label(alpha):
    """mu as a short fraction: 0, 1/3, 1, 3, 7/3, ..., inf."""
    if alpha == 0:
        return "∞"
    f = Fraction((1 - alpha) / alpha).limit_denominator(100)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def alpha_label(alpha):
    f = Fraction(alpha).limit_denominator(100)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


# --------------------------------------------------------------------------- #
# path
# --------------------------------------------------------------------------- #
def path_maps(X, labels):
    """{alpha: [Y per seed]} for PATH_ALPHAS; new multiscale runs are cached in RUNS_FILE."""
    _, _, cached_maps = load_cached_maps()
    maps = {0.0: cached_maps["K300"], 1.0: cached_maps["K10"]}
    for a in (0.25, 0.5, 0.75):
        maps[a] = cached_maps[f"alpha{a}"]
    store = load_store()
    for a in NEW_ALPHAS:
        maps[a] = []
        for s in SEEDS:
            def fit(a=a, s=s):
                P_s, P_l = scale_affinities(X)
                return TSNE(n_jobs=N_JOBS, random_state=s).fit(affinities=mix_affinities(P_s, P_l, a),
                                                                initialization="random")
            maps[a].append(cached(store, f"alpha{a}_seed{s}", fit, kind="multiscale", alpha=a, seed=s))
    return {a: maps[a] for a in PATH_ALPHAS}


def source_of(alpha):
    if alpha == 0:
        return "fig01_runs.json (t-SNE K = 300)"
    if alpha == 1:
        return "fig01_runs.json (t-SNE K = 10)"
    if alpha in (0.25, 0.5, 0.75):
        return "fig02_runs.json"
    return "fig05_runs.json"


def _near(values, best_idx, larger_is_better):
    best = values[best_idx]
    tol = NEAR_TIE * abs(best)
    return [i for i, v in enumerate(values)
            if i != best_idx and (v >= best - tol if larger_is_better else v <= best + tol)]


def choose_mu(path):
    """The three rules on the seed-mean path (list of dicts ordered by PATH_ALPHAS)."""
    a = np.array([p["alpha"] for p in path])
    Cs = np.array([p["C_s_mean"] for p in path])
    Cl = np.array([p["C_l_mean"] for p in path])
    i0, i1 = int(np.flatnonzero(a == 0)[0]), int(np.flatnonzero(a == 1)[0])
    cs = (Cs - Cs[i1]) / (Cs[i0] - Cs[i1])
    cl = (Cl - Cl[i0]) / (Cl[i1] - Cl[i0])

    def pick(name, crit, larger_is_better, candidates, extra):
        idx = np.array(candidates)
        vals = crit[idx]
        j = int(np.argmax(vals) if larger_is_better else np.argmin(vals))
        near = [int(idx[k]) for k in _near(list(vals), j, larger_is_better)]
        best = int(idx[j])
        res = {"rule": name, "alpha": float(a[best]), "mu": mu_of(a[best]), "mu_label": mu_label(a[best]),
               "criterion_at_choice": float(crit[best]),
               "within_1pct": [{"alpha": float(a[i]), "mu_label": mu_label(a[i]), "criterion": float(crit[i])}
                               for i in near],
               "criterion_per_alpha": {alpha_label(a[i]): float(crit[i]) for i in idx}}
        res.update(extra)
        return res

    everyone = list(range(len(a)))
    balanced = pick("balanced", np.sqrt(cs ** 2 + cl ** 2), False, everyone,
                    {"criterion": "sqrt(c_s^2 + c_l^2), minimised"})
    chord_d = (1 - cs - cl) / np.sqrt(2)   # signed distance from the chord c_s + c_l = 1 (> 0: below it)
    chord = pick("chord", chord_d, True, everyone,
                 {"criterion": "signed distance of (c_s, c_l) from the chord c_s + c_l = 1, maximised"})

    # L-curve: interior points, parameter t = log mu (ascending), smoothing splines x(t), y(t)
    inner = [i for i in everyone if 0 < a[i] < 1]
    inner = sorted(inner, key=lambda i: np.log(mu_of(a[i])))
    t = np.log([mu_of(a[i]) for i in inner])
    x, y = np.log(Cs[inner]), np.log(Cl[inner])
    s = len(t) * SPLINE_SIGMA ** 2
    sx, sy = UnivariateSpline(t, x, k=3, s=s), UnivariateSpline(t, y, k=3, s=s)

    def curvature(tt):
        x1, x2, y1, y2 = sx.derivative(1)(tt), sx.derivative(2)(tt), sy.derivative(1)(tt), sy.derivative(2)(tt)
        return np.abs(x1 * y2 - y1 * x2) / (x1 ** 2 + y1 ** 2) ** 1.5

    kappa = np.full(len(a), np.nan)
    kappa[inner] = curvature(t)
    tt = np.linspace(t.min(), t.max(), 2001)
    kk = curvature(tt)
    lcurve = pick("L-curve corner", kappa, True, inner,
                  {"criterion": "curvature of (log C_s, log C_l) vs log mu (smoothing spline, "
                                f"k = 3, s = n * {SPLINE_SIGMA}^2), interior points",
                   "dense_max": {"mu": float(np.exp(tt[kk.argmax()])),
                                 "alpha": float(1 / (1 + np.exp(tt[kk.argmax()]))), "curvature": float(kk.max())},
                   "spline_residual_rms": {"log_C_s": float(np.sqrt(np.mean((sx(t) - x) ** 2))),
                                           "log_C_l": float(np.sqrt(np.mean((sy(t) - y) ** 2)))}})
    norm = {alpha_label(a[i]): {"c_s": float(cs[i]), "c_l": float(cl[i])} for i in everyone}
    rules = [balanced, chord, lcurve]
    wins = {p["alpha"]: p["n_wins"] >= WIN_SEEDS for p in path}
    for r in rules:
        r["alpha_wins"] = bool(wins[r["alpha"]])
        for w in r["within_1pct"]:
            w["alpha_wins"] = bool(wins[w["alpha"]])
    return rules, norm


def path_interpolants(path):
    """Monotone cubic (PCHIP) interpolants alpha -> seed-mean C_s, C_l over the path grid."""
    a = np.array([p["alpha"] for p in path])
    o = np.argsort(a)
    Cs = np.array([p["C_s_mean"] for p in path])[o]
    Cl = np.array([p["C_l_mean"] for p in path])[o]
    return PchipInterpolator(a[o], Cs), PchipInterpolator(a[o], Cl), a[o], Cs, Cl


def continuous_rules(path):
    """Balanced and chord rules on the interpolated path; the smallest winning grid alpha."""
    f_s, f_l, a, Cs, Cl = path_interpolants(path)
    aa = np.linspace(0, 1, DENSE_N)
    Cs_end0, Cs_end1, Cl_end0, Cl_end1 = f_s(0.0), f_s(1.0), f_l(0.0), f_l(1.0)
    cs = (f_s(aa) - Cs_end1) / (Cs_end0 - Cs_end1)
    cl = (f_l(aa) - Cl_end0) / (Cl_end1 - Cl_end0)
    wins = {p["alpha"]: p["n_wins"] >= WIN_SEEDS for p in path}
    n_wins = {p["alpha"]: p["n_wins"] for p in path}

    def result(name, crit, i, criterion):
        a_star = float(aa[i])
        lo, hi = float(a[a <= a_star].max()), float(a[a >= a_star].min())
        return {"rule": name, "criterion": criterion, "alpha_star": round(a_star, 5),
                "mu_star": float((1 - a_star) / a_star), "C_s": float(f_s(a_star)), "C_l": float(f_l(a_star)),
                "criterion_at_optimum": float(crit[i]),
                "bracketing_grid_alphas": [{"alpha": lo, "n_wins": n_wins[lo]}, {"alpha": hi, "n_wins": n_wins[hi]}]}

    bal = np.sqrt(cs ** 2 + cl ** 2)
    chord = (1 - cs - cl) / np.sqrt(2)
    winning = sorted(a_ for a_, w in wins.items() if w)
    return {"interpolation": "PCHIP (monotone cubic) in alpha of the seed-mean C_s, C_l at the path grid points; "
                             f"normalised by the alpha = 0 and 1 ends; optimum on {DENSE_N} equally spaced alphas",
            "data_monotone": {"C_s_decreasing_in_alpha": bool(np.all(np.diff(Cs) < 0)),
                              "C_l_increasing_in_alpha": bool(np.all(np.diff(Cl) > 0))},
            "rules": [result("balanced", bal, int(bal.argmin()), "sqrt(c_s^2 + c_l^2), minimised"),
                      result("chord", chord, int(chord.argmax()), "distance below the chord c_s + c_l = 1, maximised")],
            "smallest_winning_alpha": winning[0],
            "smallest_winning_mu": mu_label(winning[0]),
            "winning_alphas": winning,
            "winning_alphas_contiguous": winning == [a_ for a_ in a.tolist() if winning[0] <= a_ <= winning[-1]]}


def compute_path():
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    maps = path_maps(X, labels)
    P_s, P_l = scale_affinities(X)
    path = []
    for a in PATH_ALPHAS:
        per_seed = {str(s): map_metrics(Y, labels, P_s, P_l) for s, Y in zip(SEEDS, maps[a])}
        path.append({"alpha": a, "mu": mu_of(a), "mu_label": mu_label(a), "source": source_of(a),
                     "per_seed": per_seed, **summarise(per_seed)})
    for p in path:
        p["wins"] = p["n_wins"] >= WIN_SEEDS
    rules, norm = choose_mu(path)
    data = {"notation": "P_alpha = alpha P_s + (1 - alpha) P_l; mu = (1 - alpha) / alpha; "
                        "C_s + mu C_l = (1 + mu) C_alpha + const",
            "win_rule": "tiny purity >= 0.8, mean gap >= 1.8, parent purity >= 0.98, mixing = 6/6; "
                        f"an alpha wins if >= {WIN_SEEDS}/5 seeds win",
            "path": path, "normalised_losses": norm, "rules": rules, "continuous": continuous_rules(path)}
    update_metrics("path", data)
    return data, maps, labels


def print_path(data):
    print(f"\n{'alpha':>6} {'mu':>5} | {'C_s':>6} {'C_l':>6} {'gap':>6} {'mixing':>6} | wins | tiny kept  A/B sep")
    for p in data["path"]:
        print(f"{p['alpha']:>6} {p['mu_label']:>5} | {p['C_s_mean']:6.3f} {p['C_l_mean']:6.3f} "
              f"{p['gap_ratio_mean_mean']:6.3f} {6 * p['subcluster_mixing_mean']:4.1f}/6 | {p['n_wins']}/5  | "
              f"{p['n_tiny_groups_kept']}/5       {p['n_AB_separated']}/5")
    for r in data["rules"]:
        extra = "; within 1 %: " + ", ".join(f"alpha {w['alpha']} (mu {w['mu_label']}, wins {w['alpha_wins']})"
                                             for w in r["within_1pct"]) if r["within_1pct"] else ""
        print(f"{r['rule']:>15}: alpha = {r['alpha']}, mu = {r['mu_label']}, wins = {r['alpha_wins']}{extra}")
    c = data["continuous"]
    for r in c["rules"]:
        print(f"{r['rule']:>15} (continuous): alpha* = {r['alpha_star']:.4f}, mu* = {r['mu_star']:.3f}; between "
              + ", ".join(f"alpha {b['alpha']} ({b['n_wins']}/5 wins)" for b in r["bracketing_grid_alphas"]))
    print(f"smallest winning alpha: {c['smallest_winning_alpha']} (mu {c['smallest_winning_mu']}); "
          f"winning alphas contiguous: {c['winning_alphas_contiguous']}; data monotone: {c['data_monotone']}")
    lc = data["rules"][2]
    print("L-curve curvature:", {k: round(v, 3) for k, v in lc["criterion_per_alpha"].items()},
          "dense max:", lc["dense_max"])


def main():
    data, maps, labels = compute_path()
    print_path(data)
    if "--compute" in sys.argv:
        return
    from multiscale.figures.fig05_plots import make_path_figures
    make_path_figures(data, maps, labels)


if __name__ == "__main__":
    main()

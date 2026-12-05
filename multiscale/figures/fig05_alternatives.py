"""Fig. 05b — other ways to regularize single-scale t-SNE (K = 10).

a. exaggeration for the whole run: TSNE(perplexity=10, exaggeration=gamma), gamma in {2, 4, 12}
   (random init; default early-exaggeration phase). Exaggeration gamma = adding mu = gamma - 1
   times the small-scale attraction as a penalty: no new (large-scale) information.
b. PCA initialization: TSNE(perplexity=10, initialization="pca").
c. warm start from the K = 300 map: TSNE(perplexity=10) initialised with the cached K = 300 map of
   the same seed, rescaled with openTSNE.initialization.rescale (std 1e-4).
d. the same warm start without early exaggeration (early_exaggeration_iter=0), with the K = 300 map
   rescaled (std 1e-4) and NOT rescaled (its own scale kept; openTSNE uses the array as given).
Seeds 0-4; runs cached in out/fig05_runs.json (shared with fig05_regularization_path).

Run from the repository root (after fig05_regularization_path):
    python -m multiscale.figures.fig05_alternatives            # runs + metrics + figures
    python -m multiscale.figures.fig05_alternatives --compute  # runs + metrics only
"""

import sys

import numpy as np
from openTSNE import TSNE
from openTSNE.initialization import rescale

from multiscale.data.two_groups_tiny import make_two_groups_tiny
from multiscale.figures import fig01_perplexity_dilemma as f1
from multiscale.figures.fig03_rnx import load_maps as load_cached_maps
from multiscale.figures.fig05_regularization_path import (DATA_SEED, K_L, K_S, N_JOBS, SEEDS,
                                                         cached, load_store, map_metrics, scale_affinities,
                                                         summarise, update_metrics)

GAMMAS = [2, 4, 12]
FAMILIES = {"exag2": "K = 10, exaggeration γ = 2", "exag4": "K = 10, exaggeration γ = 4",
            "exag12": "K = 10, exaggeration γ = 12", "pca": "K = 10, PCA init",
            "warm300": "K = 10, warm start (K = 300 map)",
            "warm300_noee": "K = 10, warm start (K = 300 map, rescaled), no early exaggeration",
            "warm300raw_noee": "K = 10, warm start (K = 300 map, own scale), no early exaggeration"}
SHOWN_GAMMA = 2                    # same strength as mu = 1: exaggeration gamma = penalty mu = gamma - 1


def alternative_maps(X, labels):
    """{family: [Y per seed]}; new runs cached in fig05_runs.json (PCA seed 0 from fig01's cache)."""
    store = load_store()
    _, _, cm = load_cached_maps()
    maps = {f: [] for f in FAMILIES}
    f1_store = f1._load_runs(f1._run_config())
    for s in SEEDS:
        for g in GAMMAS:
            maps[f"exag{g}"].append(cached(
                store, f"exag{g}_seed{s}",
                lambda g=g, s=s: TSNE(perplexity=K_S, exaggeration=g, n_jobs=N_JOBS, random_state=s)
                .fit(X, initialization="random"),
                kind="exaggeration", gamma=g, seed=s))
        if s == 0 and "K10_seed0_pca" in f1_store["runs"]:
            maps["pca"].append(np.array(f1_store["runs"]["K10_seed0_pca"]["Y"]))   # fig01's cached run
        else:
            maps["pca"].append(cached(
                store, f"pca_seed{s}",
                lambda s=s: TSNE(perplexity=K_S, n_jobs=N_JOBS, random_state=s).fit(X, initialization="pca"),
                kind="pca_init", seed=s))
        init = rescale(cm["K300"][s], target_std=1e-4)
        maps["warm300"].append(cached(
            store, f"warm300_seed{s}",
            lambda init=init, s=s: TSNE(perplexity=K_S, n_jobs=N_JOBS, random_state=s).fit(X, initialization=init),
            kind="warm_start_from_K300", seed=s))
        maps["warm300_noee"].append(cached(
            store, f"warm300_noee_seed{s}",
            lambda init=init, s=s: TSNE(perplexity=K_S, early_exaggeration_iter=0, n_jobs=N_JOBS, random_state=s)
            .fit(X, initialization=init),
            kind="warm_start_from_K300_no_early_exaggeration", rescaled=True, seed=s))
        raw = np.array(cm["K300"][s], dtype=float)
        maps["warm300raw_noee"].append(cached(
            store, f"warm300raw_noee_seed{s}",
            lambda raw=raw, s=s: TSNE(perplexity=K_S, early_exaggeration_iter=0, n_jobs=N_JOBS, random_state=s)
            .fit(X, initialization=raw),
            kind="warm_start_from_K300_no_early_exaggeration", rescaled=False, seed=s,
            init_std=float(raw.std(0).mean())))
    return maps


def compute_alternatives():
    X, *labels = make_two_groups_tiny(seed=DATA_SEED)
    maps = alternative_maps(X, labels)
    P_s, P_l = scale_affinities(X)
    fams = {}
    for f, Ys in maps.items():
        per_seed = {str(s): map_metrics(Y, labels, P_s, P_l) for s, Y in zip(SEEDS, Ys)}
        fams[f] = {"description": FAMILIES[f], "per_seed": per_seed, **summarise(per_seed)}
    # PCA init: identical across seeds?
    pca = maps["pca"]
    max_diff = max(float(np.abs(pca[0] - Y).max()) for Y in pca[1:])
    fams["pca"]["identical_across_seeds"] = bool(max_diff < 1e-3)
    fams["pca"]["max_abs_coordinate_diff_vs_seed0"] = max_diff
    fams["pca"]["note"] = ("seed 0 reused from fig01_runs.json (K10_seed0_pca); openTSNE's PCA init adds a "
                           "small random_state-dependent jitter, so seeds can differ")
    data = {"families": fams, "gammas": GAMMAS, "shown_gamma": SHOWN_GAMMA,
            "shown_gamma_rule": "gamma = 2: the same strength as mu = 1 (gamma - 1 = mu)",
            "any_alternative_separates_AB": any(m["n_AB_separated"] >= 4 for m in fams.values()),
            "exaggeration_as_penalty": "exaggeration gamma = adding mu = gamma - 1 times the small-scale "
                                       "attraction (no new information)",
            "K_s": K_S, "K_l": K_L}
    update_metrics("alternatives", data)
    return data, maps, labels


def print_alternatives(data):
    print(f"\n{'family':>8} | tiny kept  A/B sep  wins |  C_s mean  C_l mean | gap   mixing")
    for f, m in data["families"].items():
        print(f"{f:>8} |   {m['n_tiny_groups_kept']}/5      {m['n_AB_separated']}/5    {m['n_wins']}/5 | "
              f"{m['C_s_mean']:8.3f} {m['C_l_mean']:9.3f} | {m['gap_ratio_mean_mean']:.2f}  "
              f"{6 * m['subcluster_mixing_mean']:.1f}/6")
    p = data["families"]["pca"]
    print(f"PCA init identical across seeds: {p['identical_across_seeds']} "
          f"(max coordinate diff vs seed 0: {p['max_abs_coordinate_diff_vs_seed0']:.3g})")
    print("shown gamma:", data["shown_gamma"])


def main():
    data, maps, labels = compute_alternatives()
    print_alternatives(data)
    if "--compute" in sys.argv:
        return
    from multiscale.figures.fig05_plots import make_alternative_figures
    make_alternative_figures(data, maps, labels)


if __name__ == "__main__":
    main()

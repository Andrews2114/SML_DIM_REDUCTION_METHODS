"""Multiscale t-SNE affinities: a weighted mix of a small- and a large-perplexity P.

Notation (alpha is the weight on the SMALL scale):

    P_alpha = alpha * P_s + (1 - alpha) * P_l

where P_s and P_l are the usual symmetrised, normalised t-SNE affinity matrices
at perplexities K_s and K_l.

Also: exact dense conditional rows p_{j|i} (for the neighbour-weight sketch).
"""

import numpy as np
from openTSNE.affinity import Multiscale, PerplexityBasedNN, PrecomputedAffinities


def perplexity_affinities(X, K, n_jobs=1, random_state=None, method="exact", k_neighbors="auto"):
    """Symmetrised, normalised (joint, sum 1) sparse t-SNE affinities at perplexity K
    (openTSNE default: the 3K nearest neighbours)."""
    return PerplexityBasedNN(X, perplexity=K, method=method, n_jobs=n_jobs, k_neighbors=k_neighbors,
                             random_state=random_state, verbose=False).P


def mix_affinities(P_s, P_l, alpha):
    """openTSNE affinity object with P = alpha * P_s + (1 - alpha) * P_l."""
    P = (alpha * P_s + (1 - alpha) * P_l).tocsr()
    return PrecomputedAffinities(P, normalize=True)    # P already sums to 1; normalising is a no-op


def multiscale_affinities(X, K_s, K_l, alpha, n_jobs=1, random_state=None):
    """openTSNE affinity object with P = alpha * P_s + (1 - alpha) * P_l (exact neighbours)."""
    P_s = perplexity_affinities(X, K_s, n_jobs=n_jobs, random_state=random_state)
    P_l = perplexity_affinities(X, K_l, n_jobs=n_jobs, random_state=random_state)
    return mix_affinities(P_s, P_l, alpha)


def multiscale_sanity_check(X, K_s, K_l, n_jobs=1, random_state=None):
    """Relative Frobenius difference ||P_ours - P_ref||_F / ||P_ref||_F between our alpha = 1/2
    mixture and ``openTSNE.affinity.Multiscale(X, perplexities=[K_s, K_l])``.

    ``Multiscale`` computes every scale on the 3 * max(K) nearest neighbours, whereas P_s alone
    uses 3 * K_s; the second number rebuilds P_s on the same neighbour set to isolate that."""
    rel = lambda A, B: float(np.sqrt((A - B).power(2).sum()) / np.sqrt(B.power(2).sum()))
    ref = Multiscale(X, perplexities=[K_s, K_l], method="exact", n_jobs=n_jobs,
                     random_state=random_state, verbose=False).P
    P_l = perplexity_affinities(X, K_l, n_jobs=n_jobs, random_state=random_state)
    P_s = perplexity_affinities(X, K_s, n_jobs=n_jobs, random_state=random_state)
    k = min(X.shape[0] - 1, int(3 * K_l))
    P_s_wide = perplexity_affinities(X, K_s, n_jobs=n_jobs, random_state=random_state, k_neighbors=k)
    return {"rel_frobenius": rel(0.5 * P_s + 0.5 * P_l, ref),
            "rel_frobenius_same_neighbours": rel(0.5 * P_s_wide + 0.5 * P_l, ref),
            "note": f"P_s on its default {int(3 * K_s)} neighbours vs Multiscale's {k}; with P_s "
                    f"on {k} neighbours the matrices agree (second number)."}


def conditional_row(d2, K, tol=1e-10, max_iter=200):
    """Exact Gaussian conditional weights p_{j|i} over all other points.

    d2: squared distances from point i to the n - 1 other points (i itself excluded).
    Binary search on the precision beta = 1 / (2 sigma^2) so that the perplexity
    exp(H), H = -sum p log p (natural log), equals K."""
    d2 = d2 - d2.min()                       # shift for numerical stability (cancels in p)
    target = np.log(K)
    lo, hi, beta = 0.0, np.inf, 1.0
    for _ in range(max_iter):
        w = np.exp(-beta * d2)
        p = w / w.sum()
        H = -np.sum(p[p > 0] * np.log(p[p > 0]))
        if abs(H - target) < tol:
            break
        if H > target:                       # too flat -> sharpen
            lo = beta
            beta = beta * 2 if hi == np.inf else (beta + hi) / 2
        else:
            hi = beta
            beta = (beta + lo) / 2
    return p

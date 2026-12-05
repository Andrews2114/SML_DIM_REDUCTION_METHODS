"""t-SNE with openTSNE, single perplexity or a mixture of joint affinity matrices.

Multiscale t-SNE here means: compute the usual symmetric joint affinity matrix P_k for each
perplexity k (each sums to 1), take the weighted sum P = sum_k w_k P_k (weights sum to 1), and
optimise the ordinary t-SNE objective KL(P || Q) with that P. Initialisation is random.

Two backends:
  "opentsne" (default): sparse kNN affinities (exact kNN, k = 3 x perplexity) + FFT-accelerated
                        gradients. Fast; use for everything.
  "numpy":              dense exact affinities and exact gradients (mstsne/exact.py). O(n^2) memory,
                        fine up to a few thousand points; useful as a reference implementation.
"""
import numpy as np
import scipy.sparse as sp


def joint_affinities(X, perplexity, seed=0, n_jobs=-1, backend="opentsne"):
    """Symmetric joint affinity matrix P (sums to 1) for one perplexity."""
    if backend == "numpy":
        from mstsne import exact
        return exact.affinities(X, perp=perplexity)
    from openTSNE import affinity
    aff = affinity.PerplexityBasedNN(X, perplexity=perplexity, method="exact",
                                     random_state=seed, n_jobs=n_jobs, verbose=False)
    return aff.P


def mixture_affinities(X, perplexities, weights=None, seed=0, n_jobs=-1, backend="opentsne"):
    """P = sum_k w_k P_k, the weighted sum of the joint affinity matrices (weights default to equal)."""
    perplexities = list(perplexities)
    w = np.ones(len(perplexities)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    P = None
    for wk, k in zip(w, perplexities):
        Pk = wk * joint_affinities(X, k, seed=seed, n_jobs=n_jobs, backend=backend)
        P = Pk if P is None else P + Pk
    return P


def embed(P, seed=0, n_iter=750, exaggeration_iter=250, early_exaggeration=12.0, n_jobs=-1,
          backend="opentsne", verbose=False):
    """Optimise KL(P||Q) from a random N(0, 1e-4) initialisation. Returns an (n, 2) array."""
    if backend == "numpy":
        from mstsne import exact
        P = P.toarray() if sp.issparse(P) else P
        return exact.tsne(P, seed=seed, n_iter=n_iter, exag=early_exaggeration, exag_iter=exaggeration_iter)
    from openTSNE import TSNE, affinity, initialization
    n = P.shape[0]
    init = initialization.random(n, random_state=seed)
    t = TSNE(n_iter=n_iter - exaggeration_iter, early_exaggeration_iter=exaggeration_iter,
             early_exaggeration=early_exaggeration, n_jobs=n_jobs, random_state=seed, verbose=verbose)
    Y = t.fit(affinities=affinity.PrecomputedAffinities(sp.csr_matrix(P), normalize=True), initialization=init)
    return np.asarray(Y)


def tsne(X, perplexity=30, seed=0, backend="opentsne", **kw):
    """Single-perplexity t-SNE."""
    return embed(joint_affinities(X, perplexity, seed=seed, backend=backend), seed=seed, backend=backend, **kw)


def multiscale_tsne(X, perplexities=(10, 100), weights=None, seed=0, backend="opentsne", **kw):
    """Multiscale t-SNE: t-SNE on the weighted sum of joint affinity matrices."""
    P = mixture_affinities(X, perplexities, weights, seed=seed, backend=backend)
    return embed(P, seed=seed, backend=backend, **kw)

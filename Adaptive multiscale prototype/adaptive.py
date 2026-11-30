"""Adaptive per-point multiscale affinities (prototype).
Rule fixed in advance (no tuning on the test data):
  scales      = [5, 15, 50, 150]        (perplexities)
  group size  g_i = k* maximising d_(k+1)/d_(k) over k in [KMIN, KMAX] (distance to k-th neighbour);
                    if the max ratio < GAP_MIN, g_i = G_DEFAULT (no clear local group)
  target T_i  = clip(g_i / 2, scales[0], scales[-1])
  weights     alpha_il ∝ exp(-(ln scale_l - ln T_i)^2 / (2 TAU^2))
  P_cond[i]   = sum_l alpha_il * P^(l)[i]  ;  P = (P_cond + P_cond^T) / (2n)
"""
import numpy as np, scipy.sparse as sp
from sklearn.metrics import pairwise_distances
from sklearn.manifold._utils import _binary_search_perplexity
import openTSNE
from openTSNE import affinity

SCALES = [5, 15, 50, 150]; KMIN, KMAX, GAP_MIN, G_DEFAULT, TAU = 4, 300, 1.2, 60, 0.8

class DenseAff(affinity.Affinities):
    def __init__(self, P):
        super().__init__(verbose=False); self.P = sp.csr_matrix(P)
    def to_new(self, data, return_distances=False): raise NotImplementedError

def cond_P(D2, perp): return np.asarray(_binary_search_perplexity(D2.astype(np.float32), perp, 0), dtype=np.float64)

def group_sizes(D2, kmin=KMIN, kmax=KMAX, gap_min=GAP_MIN, default=G_DEFAULT):
    d = np.sqrt(np.sort(D2, 1)[:, 1:kmax+2])           # d[:, k-1] = distance to k-th neighbour
    ratio = d[:, kmin:kmax] / d[:, kmin-1:kmax-1]      # d_(k+1)/d_(k), k = kmin..kmax-1
    k = ratio.argmax(1) + kmin; mx = ratio.max(1)
    return np.where(mx >= gap_min, k, default), mx

THETA = 0.5
def reciprocity_T(D2, scales=SCALES, theta=THETA):
    """T_i = largest scale k whose k nearest neighbours of i mostly (>= theta) also list i among their k nearest."""
    n = len(D2); order = np.argsort(D2, 1)            # order[i,0] = i
    rank = np.empty_like(order); rank[np.arange(n)[:, None], order] = np.arange(n)[None, :]
    T = np.full(n, float(scales[0])); R = np.zeros((n, len(scales)))
    for l, k in enumerate(scales):
        nb = order[:, 1:k+1]                           # (n,k)
        R[:, l] = (rank[nb, np.arange(n)[:, None]] <= k).mean(1)
        T = np.where(R[:, l] >= theta, float(k), T)
    return T, R

def adaptive_P(X, scales=SCALES, tau=TAU, return_info=False, fixed_weights=None, rule='recip', T_override=None):
    D2 = pairwise_distances(X, squared=True); n = len(X)
    Cs = [cond_P(D2, p) for p in scales]
    if T_override is not None:
        T = np.asarray(T_override, float); g = mx = None
        lw = -(np.log(scales)[None, :] - np.log(T)[:, None])**2 / (2*tau**2)
        A = np.exp(lw - lw.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    elif fixed_weights is None:
        if rule == 'gap': g, mx = group_sizes(D2); T = np.clip(g / 2.0, scales[0], scales[-1])
        else: T, mx = reciprocity_T(D2, scales); g = None
        lw = -(np.log(scales)[None, :] - np.log(T)[:, None])**2 / (2*tau**2)
        A = np.exp(lw - lw.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    else:
        A = np.tile(np.asarray(fixed_weights, float)[None, :], (n, 1)); g = mx = T = None
    C = sum(A[:, [l]] * Cs[l] for l in range(len(scales)))
    P = (C + C.T) / (2*n)
    aff = DenseAff(P)
    return (aff, A, g, T, mx) if return_info else aff

def embed(X, aff, seed):
    init = openTSNE.initialization.random(X.shape[0], random_state=seed)
    return np.asarray(openTSNE.TSNE(n_jobs=2, random_state=seed, verbose=False).fit(X, affinities=aff, initialization=init))

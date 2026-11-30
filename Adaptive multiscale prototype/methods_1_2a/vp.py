import numpy as np, scipy.sparse as sp, adaptive as A
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
GRID = np.array([5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200])
snap = lambda T: GRID[np.abs(np.log(np.clip(T, 5, 200))[:, None] - np.log(GRID)[None, :]).argmin(1)]
def var_perp(X, T):
    n = len(X); D2 = pairwise_distances(X, squared=True); C = np.zeros((n, n)); order = np.argsort(D2, 1)
    for t in np.unique(T):
        rows = np.where(T == t)[0]; P = A.cond_P(D2, float(t))[rows]; kk = int(min(3*t, n-1))
        keep = np.zeros_like(P, bool); keep[np.arange(len(rows))[:, None], order[rows, 1:kk+1]] = True
        P = np.where(keep, P, 0); C[rows] = P / P.sum(1, keepdims=True)
    return A.DenseAff(sp.csr_matrix((C + C.T) / (2*n)))
def density_T(X, k=15, lo=10, hi=100):
    """Method 1 (pre-registered): dense (small d_k) -> hi, sparse -> lo, log-linear in the rank of d_k."""
    dk = NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X)[0][:, -1]
    q = dk.argsort().argsort() / (len(X) - 1)
    return snap(np.exp(np.log(hi) - q * (np.log(hi) - np.log(lo))))
def lid_mle(X, k=20):
    """Levina-Bickel MLE of local intrinsic dimension."""
    d = NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X)[0][:, 1:]
    return (k - 1) / np.sum(np.log(d[:, -1:] / d[:, :-1]), 1)
def lid_T(X, k=20, lo=10, hi=100):
    """Method 2a (pre-registered): 2-means on log LID; low-LID group -> lo, other -> hi."""
    l = np.log(lid_mle(X, k)); c = np.array([l.min(), l.max()])
    for _ in range(50):
        g = np.abs(l[:, None] - c[None, :]).argmin(1); c = np.array([l[g == j].mean() if (g == j).any() else c[j] for j in (0, 1)])
    return np.where(g == 0, lo, hi), np.exp(l)

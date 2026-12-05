"""Map-quality metrics shared by the multiscale figures (fig01, fig02).

All metrics are computed on a 2-D map ``Y`` with the labels of
``make_two_groups_tiny``: ``parent`` (0/1), ``sub`` (-1 for tiny points, 0..5),
``tiny`` (-1 for non-tiny points, 0..3).
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

# metric neighbourhoods
NN_TINY = 5
NN_PARENT = 15


def gap_ratios(Y, tiny):
    """Per tiny cluster c: median over c of the distance to the nearest non-tiny
    point, divided by the median nearest-neighbour distance among non-tiny points."""
    rest = tiny < 0
    nn = NearestNeighbors(n_neighbors=2).fit(Y[rest])
    scale = np.median(nn.kneighbors(Y[rest])[0][:, 1])        # [:, 0] is the point itself
    return [float(np.median(nn.kneighbors(Y[tiny == t], n_neighbors=1)[0][:, 0]) / scale)
            for t in range(tiny.max() + 1)]


def metrics(Y, parent, sub, tiny):
    """tiny purity (5-NN), parent purity (15-NN), subcluster-centroid mixing, gap ratio."""
    _, idx = NearestNeighbors(n_neighbors=NN_PARENT + 1).fit(Y).kneighbors(Y)
    idx = idx[:, 1:]                       # drop the point itself
    is_tiny = tiny >= 0
    tiny_purity = np.mean(tiny[idx[is_tiny, :NN_TINY]] == tiny[is_tiny, None])
    parent_purity = np.mean(parent[idx[~is_tiny, :NN_PARENT]] == parent[~is_tiny, None])
    C = np.array([Y[sub == s].mean(0) for s in range(6)])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    mixing = np.mean(np.argmin(D, 1) // 3 == np.arange(6) // 3)
    gaps = gap_ratios(Y, tiny)
    return {"tiny_purity": float(tiny_purity), "parent_purity": float(parent_purity),
            "subcluster_mixing": float(mixing), "gap_ratio": gaps, "gap_ratio_mean": float(np.mean(gaps))}


# --------------------------------------------------------------------------- #
# neighbourhood preservation: co-ranking matrix and R_NX (Lee & Verleysen)
# --------------------------------------------------------------------------- #
def rank_matrix(Z):
    """R[i, j] = rank of j among i's neighbours by Euclidean distance in Z (1 = nearest, i itself
    excluded; R[i, i] = 0). Ties are broken by index (stable sort)."""
    n = len(Z)
    sq = (Z ** 2).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * Z @ Z.T
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")[:, : n - 1]
    R = np.zeros((n, n), dtype=np.int64)
    R[np.arange(n)[:, None], order] = np.arange(1, n)[None, :]
    return R


def coranking_matrix(R_high, R_map):
    """C[k-1, l-1] = number of pairs (i, j), i != j, with rank k in the data and rank l in the map."""
    n = len(R_high)
    off = ~np.eye(n, dtype=bool)
    idx = (R_high[off] - 1) * (n - 1) + (R_map[off] - 1)
    return np.bincount(idx, minlength=(n - 1) ** 2).reshape(n - 1, n - 1)


def rnx_curve(R_high, Y):
    """R_NX(k) for k = 1 .. n-2 and its AUC on a log scale.

    Q_NX(k) = (1 / (k n)) sum_i |N_k^high(i) ∩ N_k^map(i)| = (1 / (k n)) sum_{a<=k, b<=k} C[a, b]
    R_NX(k) = ((n - 1) Q_NX(k) - k) / (n - 1 - k)
    AUC = sum_k R_NX(k) / k  /  sum_k 1 / k"""
    n = len(Y)
    C = coranking_matrix(R_high, rank_matrix(Y))
    cum = C.cumsum(0).cumsum(1)
    k = np.arange(1, n - 1)
    q = cum[k - 1, k - 1] / (k * n)
    r = ((n - 1) * q - k) / (n - 1 - k)
    auc = float(np.sum(r / k) / np.sum(1.0 / k))
    return r, auc


# --------------------------------------------------------------------------- #
# t-SNE losses with a dense exact Q
# --------------------------------------------------------------------------- #
def student_t_q(Y):
    """Dense t-SNE output similarities: q_ij = (1 + |y_i - y_j|^2)^-1, normalised over all i != j."""
    sq = (Y ** 2).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * Y @ Y.T, 0.0)
    W = 1.0 / (1.0 + D)
    np.fill_diagonal(W, 0.0)
    return W / W.sum()


def kl_divergence(P, Q):
    """KL(P || Q) = sum over p_ij > 0 of p_ij log(p_ij / q_ij); P sparse (joint, sum 1), Q dense."""
    P = P.tocoo()
    m = P.data > 0
    p, q = P.data[m], Q[P.row[m], P.col[m]]
    return float(np.sum(p * (np.log(p) - np.log(q))))


def entropy(P):
    """H(P) = -sum over p_ij > 0 of p_ij log p_ij (natural log); P sparse."""
    p = P.tocoo().data
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))

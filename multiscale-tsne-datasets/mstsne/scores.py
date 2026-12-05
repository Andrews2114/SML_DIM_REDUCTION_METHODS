"""Local (L) and global (G) scores for each dataset. All take (Y, X, meta) and return (L, G).

  tiny clusters  L: mean fraction of the 5 nearest map neighbours of each tiny-cluster point that are in
                    its own tiny cluster (max = 4/5 = 0.8 for 5-point clusters).
                 G: Spearman correlation between blob-centroid distances in the map and |i - j|.
  coil_digits    L: per COIL object, Spearman correlation between circular pose distance (out of 72) and
                    map distance over all pairs of its images; averaged over the 10 objects.
                 G: Spearman correlation between group-centroid distances in X (PCA 50) and in the map,
                    for the 20 groups (10 objects + 10 digit classes).
  paul15 /       L: per branch, Spearman correlation between |pseudotime difference| and map distance for
  bonemarrow        random cell pairs within the branch (20 000 pairs, fixed seed); averaged over 2 branches.
                 G: Spearman correlation between cluster-centroid distances in X (PCA 50) and in the map.
"""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def _rho(a, b):
    return float(spearmanr(a, b).correlation)


def centroid_rho(X, Y, labels, groups=None):
    groups = np.unique(labels) if groups is None else groups
    CX = np.array([X[labels == g].mean(0) for g in groups])
    CY = np.array([Y[labels == g].mean(0) for g in groups])
    return _rho(pdist(CX), pdist(CY))


def tiny_scores(Y, X, meta, k=5):
    tiny, blob = meta["tiny"], meta["blob"]
    idx = np.where(tiny >= 0)[0]
    _, nn = cKDTree(Y).query(Y[idx], k + 1)
    nn = nn[:, 1:]                                   # drop the point itself
    L = float((tiny[nn] == tiny[idx, None]).mean())
    C = np.array([Y[blob == b].mean(0) for b in range(6)])
    G = _rho(pdist(C), pdist(np.arange(6.0)[:, None]))
    return L, G


def coil_scores(Y, X, meta):
    obj, pose = meta["coil_object"], meta["pose"]
    rs = []
    for o in np.unique(obj[obj > 0]):
        i = np.where(obj == o)[0]
        d = pdist(pose[i, None].astype(float))
        d = np.minimum(d, 72 - d)                   # circular pose distance
        rs.append(_rho(d, pdist(Y[i])))
    L = float(np.mean(rs))
    G = centroid_rho(X, Y, meta["label"])
    return L, G


def _branch_rho(Y, pt, idx, n_pairs=20000, seed=0):
    r = np.random.RandomState(seed)
    a, b = r.choice(idx, n_pairs), r.choice(idx, n_pairs)
    keep = a != b
    a, b = a[keep], b[keep]
    return _rho(np.abs(pt[a] - pt[b]), np.linalg.norm(Y[a] - Y[b], axis=1))


def paul15_scores(Y, X, meta):
    pt, br = meta["pseudotime"], meta["branch"]
    L = float(np.mean([_branch_rho(Y, pt, np.where(br == b)[0]) for b in ("erythroid", "myeloid")]))
    return L, centroid_rho(X, Y, meta["label"])


def bonemarrow_scores(Y, X, meta):
    pt = meta["pseudotime"]
    L = float(np.mean([_branch_rho(Y, pt, np.where(meta[b])[0]) for b in ("branch_erythroid", "branch_monocyte")]))
    return L, centroid_rho(X, Y, meta["label"])


SCORERS = {
    "tiny_n8_off3.0": tiny_scores,
    "tiny_n5_off2.5": tiny_scores,
    "coil_digits": coil_scores,
    "paul15": paul15_scores,
    "bonemarrow_sub3000_seed0": bonemarrow_scores,
    "bonemarrow_sub3000_exact": bonemarrow_scores,
}


def score(name, Y, X, meta):
    """(L, G) for an embedding Y of dataset `name`."""
    return SCORERS[name](np.asarray(Y), X, meta)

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

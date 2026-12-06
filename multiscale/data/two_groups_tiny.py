"""Two large groups, each made of subclusters, plus a few tiny clusters.

The dataset has structure at three scales:

* **parents (coarse structure):** two large groups A and B, far apart
  (``d_parent``). Separating A from B needs large-scale information.
* **subclusters (fine structure):** each parent consists of 3 Gaussian
  subclusters of ``n_sub`` points, placed at distance ``d_sub`` from the parent
  centre. They are the pieces a local method sees.
* **tiny clusters (smallest structure):** 4 very tight groups of ``n_tiny``
  points, each sitting at distance ``d_tiny`` from one subcluster centre (two in
  A, two in B). Seeing them needs small-scale information only.

All clusters are isotropic Gaussians in ``dim`` dimensions; every direction is a
random unit vector fixed by ``seed``.

In high dimension a Gaussian cluster is a thin shell of radius ≈ sd·sqrt(dim)
(≈ 7 here). The tiny clusters sit near the edge of their host's shell
(d_tiny = 6): a small neighbourhood keeps them as separate groups, a large one
merges them visually into the host.
"""

import numpy as np


def _unit(rng, dim):
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def make_two_groups_tiny(dim=50, n_sub=150, n_tiny=8, d_parent=20.0, d_sub=6.0, d_tiny=6.0,
                         sd_sub=1.0, sd_tiny=0.3, seed=0):
    """Returns X (n, dim), parent (n,) in {0, 1}, sub (n,) in {-1, 0..5}, tiny (n,) in {-1, 0..3}.

    Subclusters 0-2 belong to parent A (centred at the origin), 3-5 to parent B
    (at distance ``d_parent`` along a random direction). Tiny points get
    ``sub = -1``, ``tiny`` in 0..3 and the parent of the subcluster they are
    attached to; all other points have ``tiny = -1``.
    Default size: 2*3*150 + 4*8 = 932 points.
    """
    rng = np.random.default_rng(seed)
    parent_centres = [np.zeros(dim), d_parent * _unit(rng, dim)]
    sub_centres = []
    for p in range(2):
        for _ in range(3):
            sub_centres.append(parent_centres[p] + d_sub * _unit(rng, dim))

    # two tiny clusters per parent, attached to two distinct subclusters of it
    hosts = list(rng.choice(3, size=2, replace=False)) + list(3 + rng.choice(3, size=2, replace=False))
    tiny_centres = [sub_centres[h] + d_tiny * _unit(rng, dim) for h in hosts]

    X, parent, sub, tiny = [], [], [], []
    for s, c in enumerate(sub_centres):
        X.append(c + sd_sub * rng.standard_normal((n_sub, dim)))
        parent += [s // 3] * n_sub
        sub += [s] * n_sub
        tiny += [-1] * n_sub
    for t, (h, c) in enumerate(zip(hosts, tiny_centres)):
        X.append(c + sd_tiny * rng.standard_normal((n_tiny, dim)))
        parent += [h // 3] * n_tiny
        sub += [-1] * n_tiny
        tiny += [t] * n_tiny

    return (np.vstack(X), np.array(parent), np.array(sub), np.array(tiny))


def make_two_groups_tiny_2d(n_sub=150, n_tiny=8, group_dist=24.0, r_sub=5.5, d_tiny=3.5, sd_sub=1.0,
                            sd_tiny=0.25, seed=0):
    """The same three-scale structure with the points truly in the plane (for pictures of p_{j|i}).

    Group A centred at (0, 0), group B at (``group_dist``, 0). Each group has 3 subclusters of ``n_sub``
    points (sd ``sd_sub``) centred at radius ``r_sub`` from the group centre at angles 90, 210, 330 deg.
    4 tiny groups of ``n_tiny`` points (sd ``sd_tiny``), two per group, each ``d_tiny`` from the centre of
    its host subcluster, pointing away from the group centre (just outside the host). Hosts are drawn as in
    ``make_two_groups_tiny`` (two distinct subclusters per group).
    Same outputs and point order as ``make_two_groups_tiny``: X (n, 2), parent, sub, tiny; 932 points.
    """
    rng = np.random.default_rng(seed)
    group_centres = [np.zeros(2), np.array([group_dist, 0.0])]
    angles = np.deg2rad([90.0, 210.0, 330.0])
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])
    sub_centres = [group_centres[p] + r_sub * d for p in range(2) for d in dirs]
    sub_dirs = [d for _ in range(2) for d in dirs]
    hosts = list(rng.choice(3, size=2, replace=False)) + list(3 + rng.choice(3, size=2, replace=False))
    tiny_centres = [sub_centres[h] + d_tiny * sub_dirs[h] for h in hosts]

    X, parent, sub, tiny = [], [], [], []
    for s, c in enumerate(sub_centres):
        X.append(c + sd_sub * rng.standard_normal((n_sub, 2)))
        parent += [s // 3] * n_sub
        sub += [s] * n_sub
        tiny += [-1] * n_sub
    for t, (h, c) in enumerate(zip(hosts, tiny_centres)):
        X.append(c + sd_tiny * rng.standard_normal((n_tiny, 2)))
        parent += [h // 3] * n_tiny
        sub += [-1] * n_tiny
        tiny += [t] * n_tiny

    return (np.vstack(X), np.array(parent), np.array(sub), np.array(tiny))

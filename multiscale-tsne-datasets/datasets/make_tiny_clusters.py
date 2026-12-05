"""Tiny clusters (synthetic): 6 blobs of 100 points (30-D, sd 1) spaced 7 apart along a line,
plus 4 tiny clusters beside blobs 2-5, pushed sideways off the line. No PCA.

  tiny_n8_off3.0: 8 points per tiny cluster, offset 3.0  (632 points)
  tiny_n5_off2.5: 5 points per tiny cluster, offset 2.5  (620 points)

Columns: label (0-5 blobs, 6-9 tiny clusters), blob (0-5, -1 for tiny points),
tiny (0-3, -1 for blob points).
Usage: python -m datasets.make_tiny_clusters
"""
import numpy as np
from datasets.io import save


def make(seed=0, d=30, K=6, n_blob=100, delta=7.0, tiny_at=(1, 2, 3, 4), n_tiny=8, off=3.0, sig_tiny=0.6):
    r = np.random.RandomState(seed)
    u = r.randn(d); u /= np.linalg.norm(u)
    X, blob, tiny = [], [], []
    for k in range(K):
        X.append(k * delta * u + r.randn(n_blob, d)); blob += [k] * n_blob; tiny += [-1] * n_blob
    for t, k in enumerate(tiny_at):
        v = r.randn(d); v -= v.dot(u) * u; v /= np.linalg.norm(v)
        X.append(k * delta * u + off * v + sig_tiny * r.randn(n_tiny, d)); blob += [-1] * n_tiny; tiny += [t] * n_tiny
    return np.vstack(X), np.array(blob), np.array(tiny)


def main():
    for name, kw in [("tiny_n8_off3.0", dict(n_tiny=8, off=3.0)), ("tiny_n5_off2.5", dict(n_tiny=5, off=2.5))]:
        X, blob, tiny = make(**kw)
        label = np.where(blob >= 0, blob, 6 + tiny)
        save(name, X, dict(label=label, blob=blob, tiny=tiny))


if __name__ == "__main__":
    main()

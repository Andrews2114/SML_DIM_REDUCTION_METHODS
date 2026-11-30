"""Synthetic 'trajectory next to blobs': a folded 1-D curve (zigzag of 5 arms, length 20, arm spacing 2) in a random
2-plane of R^30 with small isotropic noise, plus a chain of 6 Gaussian blobs (100 pts, sigma 1, spacing 7) placed away.
Curve wants a SMALL neighbourhood (large ones short-circuit across arms); blob chain wants a LARGE one (global order)."""
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
D = 30
def make(seed=0, arms=5, L=20.0, s=2.0, h=0.25, noise=0.05, K=6, n_blob=100, delta=7.0):
    rng = np.random.RandomState(seed); pts = []; t = []; cur = 0.0
    for a in range(arms):
        ys = np.arange(0, L, h); ys = ys if a % 2 == 0 else ys[::-1]
        for y in ys: pts.append((a*s, y)); t.append(cur); cur += h
        if a < arms - 1:
            yend = ys[-1]
            for x in np.arange(a*s + h, (a+1)*s, h): pts.append((x, yend)); t.append(cur); cur += h
    P2 = np.array(pts); Q = np.linalg.qr(rng.randn(D, 2))[0]
    C = P2 @ Q.T + noise * rng.randn(len(P2), D)
    u = rng.randn(D); u /= np.linalg.norm(u); off = rng.randn(D); off = 60 * off / np.linalg.norm(off)
    B = np.vstack([off + k*delta*u + rng.randn(n_blob, D) for k in range(K)])
    X = np.vstack([C, B]); iscurve = np.r_[np.ones(len(C), bool), np.zeros(len(B), bool)]
    blob = np.r_[-np.ones(len(C), int), np.repeat(np.arange(K), n_blob)]; tt = np.r_[np.array(t), -np.ones(len(B))]
    return X, iscurve, blob, tt, K
def metrics(Y, iscurve, blob, tt, K, k=10):
    ci = np.where(iscurve)[0]; Yc = Y[ci]; tc = tt[ci]; n = len(ci)
    true_nn = NearestNeighbors(n_neighbors=k+1).fit(tc[:, None]).kneighbors(tc[:, None], return_distance=False)[:, 1:]
    map_nn = NearestNeighbors(n_neighbors=k+1).fit(Yc).kneighbors(Yc, return_distance=False)[:, 1:]
    cont = float(np.mean([len(set(a) & set(b))/k for a, b in zip(true_nn, map_nn)]))
    rng = np.random.RandomState(0); i, j = rng.randint(0, n, 4000), rng.randint(0, n, 4000)
    corder = float(spearmanr(np.abs(tc[i]-tc[j]), np.linalg.norm(Yc[i]-Yc[j], axis=1))[0])
    cen = np.array([Y[blob == b].mean(0) for b in range(K)]); bo = float(spearmanr(pdist(cen), pdist(np.arange(K)[:, None]))[0])
    return dict(curve_cont=cont, curve_order=corder, blob_order=bo)

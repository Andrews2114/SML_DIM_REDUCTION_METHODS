"""Exact t-SNE in NumPy with custom affinities (single-scale, multiscale, per-point scale)."""
import numpy as np


def sqdist(X):
    s = (X ** 2).sum(1)
    D = s[:, None] + s[None, :] - 2 * X @ X.T
    np.maximum(D, 0, out=D)
    np.fill_diagonal(D, 0.0)
    return D


def conditional_P(D, perp, tol=1e-6, max_iter=200):
    """Row-stochastic Gaussian affinities p_{j|i}; per-row precision found by bisection
    so that exp(H(P_i)) = perp (perp may be a scalar or a length-n vector)."""
    n = D.shape[0]
    target = np.log(np.broadcast_to(np.asarray(perp, float), (n,)))
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    Dm -= Dm.min(1, keepdims=True)           # shift for stability; does not change P
    np.fill_diagonal(Dm, 0.0)
    mask = ~np.eye(n, dtype=bool)
    beta = np.full(n, 1.0 / np.median(D[mask]))
    lo, hi = np.zeros(n), np.full(n, np.inf)
    for _ in range(max_iter):
        W = np.exp(-Dm * beta[:, None]) * mask
        Z = W.sum(1)
        P = W / Z[:, None]
        H = np.log(Z) + beta * (Dm * P).sum(1)
        diff = H - target
        if np.abs(diff).max() < tol:
            break
        up = diff > 0                          # entropy too large -> increase precision
        lo = np.where(up, beta, lo)
        hi = np.where(up, hi, beta)
        beta = np.where(up, np.where(np.isinf(hi), beta * 2, (beta + hi) / 2), (beta + lo) / 2)
    return P


def joint(Pc):
    n = Pc.shape[0]
    return (Pc + Pc.T) / (2 * n)


def affinities(X, perp=None, perps=None, weights=None, field=None):
    """perp: single scale. perps+weights: global multiscale mixture (Def. 8.1).
    perps+field (int array of scale indices): per-point scale field (one-hot weights)."""
    D = sqdist(X)
    if perp is not None:
        return joint(conditional_P(D, perp))
    perps = np.asarray(perps, float)
    if field is not None:
        return joint(conditional_P(D, perps[np.asarray(field)]))
    weights = np.ones(len(perps)) / len(perps) if weights is None else np.asarray(weights, float)
    Pc = sum(w * conditional_P(D, k) for w, k in zip(weights, perps) if w > 0)
    return joint(Pc)


def kl(P, Y):
    W = 1.0 / (1.0 + sqdist(Y))
    np.fill_diagonal(W, 0.0)
    Q = W / W.sum()
    m = P > 0
    return float((P[m] * np.log(P[m] / np.maximum(Q[m], 1e-300))).sum())


def tsne(P, init="random", seed=0, n_iter=750, exag=12.0, exag_iter=250, X=None, lr=None):
    """Gradient descent with momentum and gains (van der Maaten 2008 / 2014 defaults)."""
    rng = np.random.default_rng(seed)
    n = P.shape[0]
    if init == "pca":
        Xc = X - X.mean(0)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        Y = U[:, :2] * S[:2]
        Y = Y / Y[:, 0].std() * 1e-4
    else:
        Y = rng.normal(0, 1e-4, (n, 2))
    lr = max(n / exag, 50.0) if lr is None else lr
    upd = np.zeros_like(Y)
    gains = np.ones_like(Y)
    for it in range(n_iter):
        a = exag if it < exag_iter else 1.0
        mom = 0.5 if it < exag_iter else 0.8
        W = 1.0 / (1.0 + sqdist(Y))
        np.fill_diagonal(W, 0.0)
        Q = W / W.sum()
        G = (a * P - Q) * W
        grad = 4.0 * (G.sum(1)[:, None] * Y - G @ Y)
        inc = np.sign(grad) != np.sign(upd)
        gains = np.where(inc, gains + 0.2, gains * 0.8)
        np.maximum(gains, 0.01, out=gains)
        upd = mom * upd - lr * gains * grad
        Y = Y + upd
        Y -= Y.mean(0)
    return Y


def levina_bickel(X, k=20):
    """Per-point MLE of intrinsic dimension (Levina & Bickel 2004), (k-1)/sum log(T_k/T_j)."""
    D = np.sqrt(sqdist(X))
    np.fill_diagonal(D, np.inf)
    T = np.sort(D, 1)[:, :k]
    S = np.log(T[:, -1:] / T[:, :-1]).sum(1)
    return (k - 1) / S


def two_means_threshold(z):
    zs = np.sort(z)
    best, tau = np.inf, None
    for i in range(1, len(zs)):
        a, b = zs[:i], zs[i:]
        sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if sse < best:
            best, tau = sse, (a.mean() + b.mean()) / 2
    return tau


def method_2a_field(X, k=20):
    z = np.log(levina_bickel(X, k))
    tau = two_means_threshold(z)
    return (z > tau).astype(int), z     # 0 -> small perplexity, 1 -> large

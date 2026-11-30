import json, numpy as np, scipy.sparse as sp, adaptive as A, designed2 as D
from sklearn.metrics import pairwise_distances
X, blob, tiny, K = D.make(); tm = tiny >= 0; n = len(X); D2 = pairwise_distances(X, squared=True)
def var_perp(T):
    """each row i uses ONE Gaussian calibrated to perplexity T_i (no mixing)"""
    C = np.zeros((n, n))
    for t in np.unique(T): C[T == t] = A.cond_P(D2, float(t))[T == t]
    return A.DenseAff((C + C.T) / (2*n))
SEEDS = 8; res = {}
def run(label, aff):
    r = [D.metrics(A.embed(X, aff, s), blob, tiny, K) for s in range(SEEDS)]
    f = lambda i: (float(np.mean([x[i] for x in r])), float(np.std([x[i] for x in r], ddof=1)/np.sqrt(SEEDS)))
    res[label] = dict(order=f(0), tiny=f(1)); print(label, {k: tuple(np.round(v, 3)) for k, v in res[label].items()}, flush=True)
for tb in (50, 150):
    T = np.where(tm, 5.0, float(tb))
    run(f'variable perplexity (tiny 5, blob {tb}), no mixing', var_perp(T))
    run(f'oracle adaptive MIXTURE (tiny 5, blob {tb})', A.adaptive_P(X, T_override=T))
json.dump(res, open('varperp_results.json', 'w'), indent=1)

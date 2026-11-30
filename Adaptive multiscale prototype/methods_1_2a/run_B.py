import json, numpy as np, vp, sweep as S, adaptive as A, designed2 as D
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
out = {}
# tiny-cluster
X, blob, tiny, K = D.make(); Td = vp.density_T(X); tm = tiny >= 0
out['tiny_info'] = dict(T_tiny_median=float(np.median(Td[tm])), T_blob_median=float(np.median(Td[~tm])))
for nm, aff in {'S30': S.make_aff(X, [30], [1.]), 'S75': S.make_aff(X, [75], [1.]), 'M1 density': vp.var_perp(X, Td)}.items():
    out.setdefault('tiny', {})[nm] = [dict(zip(('order', 'tiny', 'blobp'), D.metrics(A.embed(X, aff, s), blob, tiny, K))) for s in range(5)]
print('tiny', out['tiny_info'], {k: [round(np.mean([r[m] for r in v]), 3) for m in ('order', 'tiny')] for k, v in out['tiny'].items()}, flush=True)
# digits, same cells as earlier test
d = load_digits(); Xall = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(d.data)); yall = d.target
for r in (4, 8, 9):
    for sub in range(2):
        rng = np.random.RandomState(1000*r + sub); kept = rng.choice(np.where(yall == r)[0], 8, replace=False)
        idx = np.sort(np.concatenate([np.where(yall != r)[0], kept])); X = Xall[idx]; y = yall[idx]; isr = np.isin(idx, kept); ri = np.where(isr)[0]
        cls = [c for c in range(10) if c != r]; cenH = np.array([X[y == c].mean(0) for c in cls]); Td = vp.density_T(X)
        recs = []
        for s in range(3):
            Y = A.embed(X, vp.var_perp(X, Td), s); nn = NearestNeighbors(n_neighbors=8).fit(Y).kneighbors(Y[ri], return_distance=False)[:, 1:]
            recs.append(dict(rare=float(isr[nn].mean()), glob=float(spearmanr(pdist(cenH), pdist(np.array([Y[y == c].mean(0) for c in cls])))[0])))
        out.setdefault('digits', {})[f'r{r}_s{sub}'] = dict(recs=recs, T_rare_median=float(np.median(Td[isr])))
        print('digits', r, sub, round(np.mean([x['rare'] for x in recs]), 2), round(np.mean([x['glob'] for x in recs]), 2), 'T_rare', np.median(Td[isr]), flush=True)
json.dump(out, open('B_results.json', 'w'))

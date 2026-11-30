import json, numpy as np, vp, adaptive as A, sys
sys.path.insert(0, '/home/claude/det')
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import trustworthiness
Dp = np.load('det_prep.npz', allow_pickle=True); X, lab, names = Dp['X'], Dp['marker'], list(Dp['names']); lm = lab >= 0
RARE = [names.index(t) for t in ('Megakaryocyte', 'DC', 'FCGR3Amono', 'NK')]; cenH = np.array([X[lab == k].mean(0) for k in range(len(names))])
T = vp.density_T(X); aff = vp.var_perp(X, T); rows = []
for s in range(5):
    Y = A.embed(X, aff, s); Yl, ll = Y[lm], lab[lm]; nn = NearestNeighbors(n_neighbors=11).fit(Yl).kneighbors(Yl, return_distance=False)[:, 1:]
    pur = np.array([(ll[nn[i]] == ll[i]).mean() for i in range(len(ll))])
    rows.append(dict(rare4=float(pur[np.isin(ll, RARE)].mean()), cpd=float(spearmanr(pdist(cenH), pdist(np.array([Y[lab == k].mean(0) for k in range(len(names))])))[0]), trust=float(trustworthiness(X, Y, n_neighbors=15))))
json.dump(dict(rows=rows, T_rare_median={names[k]: float(np.median(T[lab == k])) for k in RARE}), open('pbmc_m1.json', 'w'))
print({k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}, {names[k]: float(np.median(T[lab == k])) for k in RARE})

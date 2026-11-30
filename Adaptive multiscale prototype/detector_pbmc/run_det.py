import sys, json, os, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
import adaptive as A, sweep as S
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.manifold import trustworthiness
D = np.load('pbmc/det_prep.npz', allow_pickle=True); X = D['X']; l1 = D['leiden1']; lab = D['marker']; names = list(D['names']); n = len(X)
lm = lab >= 0; RARE = [names.index(t) for t in ('Megakaryocyte', 'DC', 'FCGR3Amono', 'NK')]; RARE2 = [names.index(t) for t in ('Megakaryocyte', 'DC')]
D2 = pairwise_distances(X, squared=True)
hd15 = NearestNeighbors(n_neighbors=16).fit(X).kneighbors(X, return_distance=False)[:, 1:]
cenH = np.array([X[lab == k].mean(0) for k in range(len(names))])
GRID = np.array([5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200])
def detector_T():
    sizes = np.bincount(l1)[l1]; T = np.clip(sizes / 2.0, 5, 200)
    return GRID[np.abs(np.log(T)[:, None] - np.log(GRID)[None, :]).argmin(1)], sizes
def var_perp(T):
    C = np.zeros((n, n)); order = np.argsort(D2, 1)
    for t in np.unique(T):
        rows = np.where(T == t)[0]; P = A.cond_P(D2, float(t))[rows]; kk = int(min(3*t, n-1))
        keep = np.zeros_like(P, bool); keep[np.arange(len(rows))[:, None], order[rows, 1:kk+1]] = True
        P = np.where(keep, P, 0); C[rows] = P / P.sum(1, keepdims=True)
    return A.DenseAff(sp.csr_matrix((C + C.T) / (2*n)))
def metrics(Y):
    nnY = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    out = dict(trust=float(trustworthiness(X, Y, n_neighbors=15)), knnpres=float(np.mean([len(set(a) & set(b))/15 for a, b in zip(hd15, nnY)])))
    Yl, ll = Y[lm], lab[lm]; nn = NearestNeighbors(n_neighbors=11).fit(Yl).kneighbors(Yl, return_distance=False)[:, 1:]
    pur = np.array([(ll[nn[i]] == ll[i]).mean() for i in range(len(ll))])
    out['rare4'] = float(pur[np.isin(ll, RARE)].mean()); out['rare2'] = float(pur[np.isin(ll, RARE2)].mean())
    out['acc'] = float(cross_val_score(KNeighborsClassifier(15), Yl, ll, cv=5).mean())
    cenY = np.array([Y[lab == k].mean(0) for k in range(len(names))]); out['cpd'] = float(spearmanr(pdist(cenH), pdist(cenY))[0])
    return out
SEEDS = 5; os.makedirs('out', exist_ok=True)
T, sizes = detector_T(); print('detector T values by leiden1 cluster:', {int(c): (int((l1 == c).sum()), int(T[l1 == c][0])) for c in np.unique(l1)}, flush=True)
POL = {f'S{p}': (lambda p=p: S.make_aff(X, [p], [1.0], seed=0)) for p in (5, 10, 20, 30, 50, 100, 200)}
POL['MS-E{10,100}'] = lambda: S.make_aff(X, [10, 100], [10/110, 100/110], seed=0)
POL['D1 variable perplexity'] = lambda: var_perp(T)
for name, mk in POL.items():
    f = f'out/{name}.json'
    if os.path.exists(f): continue
    aff = mk(); rows = []
    for s in range(SEEDS): rows.append(metrics(A.embed(X, aff, s)))
    json.dump(rows, open(f, 'w'))
    print(name, {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}, flush=True)
